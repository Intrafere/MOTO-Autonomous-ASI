"""
Coordinator - orchestrates submitters, validator, queue, and RAG system.
Manages the overall aggregator workflow.
"""
import asyncio
import json
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple
import logging
from types import SimpleNamespace
from pathlib import Path
import aiofiles

from backend.shared.role_temperature import duplicate_variants
from backend.shared.config import system_config, rag_config
from backend.shared.models import (
    DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    ModelConfig,
    ProofAttemptFeedback,
    Submission,
    SubmitterConfig,
    SystemStatus,
    ValidationResult,
    WorkflowTask,
)
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.rag_lock import rag_operation_lock
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.free_model_manager import free_model_manager
from backend.shared.path_safety import resolve_path_within_root, validate_single_path_component
from backend.shared.log_redaction import redact_log_text
from backend.shared.lean4_client import (
    LEAN_WORKSPACE_REPAIR_REQUIRED_REASON,
    LeanWorkspaceRepairRequiredError,
)
from backend.shared.provider_errors import ProviderRepairRequiredError
from backend.shared.openrouter_client import sanitize_provider_error_text
from backend.shared.provider_route_identity import (
    merge_route_identity,
    role_label as provider_role_label,
    with_route_identity,
)
from backend.shared.context_overflow import (
    CONTEXT_OVERFLOW_RESOLUTION,
    CONTEXT_OVERFLOW_STOP_MESSAGE,
    CONTEXT_OVERFLOW_STOP_REASON,
    context_overflow_model_payload,
    context_overflow_token_payload,
)
from backend.shared.atomic_json import atomic_write_text
from backend.shared.activity import normalize_activity_payload
from backend.shared.model_output_contract import (
    ModelOutputContractError,
    wait_after_repeated_contract_failure,
)
from backend.aggregator.agents.submitter import SubmitterAgent, free_model_exhaustion_route_identity
from backend.aggregator.agents.validator import (
    BatchValidationInterruptedError,
    ValidatorAgent,
    ValidatorOutputContractError,
)
from backend.aggregator.core.context_allocator import ContextAllocationError
from backend.aggregator.core.queue_manager import queue_manager
from backend.aggregator.core.rag_manager import rag_manager
from backend.aggregator.memory.shared_training import shared_training_memory
from backend.aggregator.memory.event_log import event_log
from backend.aggregator.memory.local_training import LocalTrainingMemory

logger = logging.getLogger(__name__)

# Submission metadata mark: the accepted entry is already in the brainstorm database.
_BRAINSTORM_ENTRY_ADDED = "brainstorm_entry_added"

# Operational Live Activity: a validator reply that could not be used as decisions.
VALIDATOR_CONTRACT_EVENT = "validator_output_contract_failed"
# Operational Live Activity: an internal error stopped a batch validation before
# any model reply was judged. Not a model-output contract failure.
VALIDATOR_BATCH_INTERRUPTED_EVENT = "validator_batch_interrupted"
# Pause before validating restored submissions after an internal batch interruption.
BATCH_INTERRUPTION_RETRY_SECONDS = 2


async def _cancel_and_drain_task(task: asyncio.Task) -> None:
    """Cancel a task, suppressing only cancellation while preserving real failures."""
    task.cancel()
    for result in await asyncio.gather(task, return_exceptions=True):
        if isinstance(result, asyncio.CancelledError):
            continue
        if isinstance(result, BaseException):
            raise result


def _resolve_uploaded_user_file(file_ref: str, *, allow_trusted_context_files: bool = False) -> Optional[Path]:
    """Resolve a user upload reference without exposing arbitrary local files."""
    raw_ref = str(file_ref or "").strip()
    if not raw_ref:
        return None

    uploads_root = Path(system_config.user_uploads_dir).resolve()
    data_root = Path(system_config.data_dir).resolve()

    # Public uploads are logical filenames. Absolute paths are only accepted
    # after the same root-containment check, so a caller cannot expand access.
    try:
        if Path(raw_ref).is_absolute():
            return resolve_path_within_root(uploads_root, raw_ref)

        safe_filename = validate_single_path_component(raw_ref, "uploaded filename")
        return resolve_path_within_root(uploads_root, safe_filename)
    except ValueError as exc:
        upload_error = exc

    if allow_trusted_context_files:
        try:
            return resolve_path_within_root(data_root, raw_ref)
        except ValueError:
            pass

    logger.warning("Rejected unsafe uploaded file reference: %s", redact_log_text(upload_error, 240))
    return None


class Coordinator:
    """
    Coordinates the entire aggregator system.
    - Manages 1-10 submitter agents (parallel) - each can use different models
    - Manages 1 validator agent (sequential) - single Markov chain evolution
    - Handles queue and validation loop
    - Broadcasts events via WebSocket
    """
    
    def __init__(self):
        self.submitters: List[SubmitterAgent] = []
        self.validator: Optional[ValidatorAgent] = None
        self.is_running = False
        
        # Stats
        self.total_submissions = 0
        self.total_acceptances = 0
        self.total_rejections = 0
        
        # Cleanup review stats
        self.cleanup_reviews_performed = 0
        self.removals_proposed = 0
        self.removals_executed = 0

        # Submissions restored after an unusable validator reply are validated
        # one at a time; this counts how many single validations remain.
        self._individual_validations_pending = 0
        # Unusable validator replies this run (distinct activity identity per event).
        self.validator_contract_failures = 0
        # Unusable validator replies since the last successful validation; from
        # the second one each further try waits a little longer (never capped).
        self._consecutive_validator_contract_failures = 0
        # Stable owning-run ID set by initialize(); scopes this run's activity.
        self.proof_context_requesting_run_id = ""
        # Submissions already restored once after an unusable validator reply. A
        # lone repeat goes to the back of the queue so it cannot pin the queue.
        self._contract_restored_ids: set = set()

        # WebSocket broadcaster (set by FastAPI app)
        self.websocket_broadcaster: Optional[Callable] = None
        
        # Tasks
        self._validator_task: Optional[asyncio.Task] = None
        self._main_task: Optional[asyncio.Task] = None  # For single-model mode
        self._rechunk_task: Optional[asyncio.Task] = None
        self._rechunk_follow_up_requested = False
        self._rechunk_callback_set = False
        
        # Single-model mode detection
        self.single_model_mode = False
        self.submitter_configs: List[SubmitterConfig] = []
        self.validator_model = ""
        self.validator_provider = "lm_studio"
        self.validator_openrouter_provider: Optional[str] = None
        self.validator_openrouter_reasoning_effort = "auto"
        self.validator_lm_studio_fallback: Optional[str] = None
        self.validator_context_window = rag_config.validator_context_window
        self.validator_max_tokens = rag_config.validator_max_output_tokens
        self.validator_supercharge_enabled = False
        self.validator_supercharge_acceptance_depth = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
        self.validator_temperature: Optional[float] = None
        self.validator_max_call_seconds: Optional[int] = None
        
        # Workflow tracking
        self.workflow_tasks: List[WorkflowTask] = []
        self.completed_task_ids: set = set()
        self.current_task_sequence: int = 0
        self.current_task_id: Optional[str] = None  # Currently executing task
        
        # Submitter pause control (queue overflow prevention)
        self.should_pause_submitters = False  # Flag to pause submitters when queue >= 10
        
        # Cleanup review toggle (disabled for short-lived mini-brainstorm phases)
        self.enable_cleanup_review = True
        self.creativity_emphasis_boost_enabled = False
        self.persist_event_log = True
        self.fatal_error_message: Optional[str] = None
        self.fatal_error_type: Optional[str] = None
        self.fatal_error_payload: Optional[Dict[str, Any]] = None
        self.disabled_submitter_ids: set[int] = set()

        # Optional source-level hard cap used by autonomous brainstorm mode.
        self.max_total_acceptances: Optional[int] = None
        self.acceptance_count_offset: int = 0
        self.acceptance_cap_callback: Optional[Callable[[int], Any]] = None
        self._completion_review_guidance_provider: Optional[
            Callable[[], Awaitable[Sequence[str]]]
        ] = None
        # Keeps a proof being saved while the brainstorm stops alive until done.
        self._proof_rescue_task: Optional[asyncio.Task] = None
        self._acceptance_cap_reached = False
        self.top_level_terminal_callback: Optional[Callable[[], Any]] = None

    def _notify_top_level_terminal(self) -> None:
        """Notify a route-owned top-level lifecycle without affecting child coordinators."""
        if self.top_level_terminal_callback:
            try:
                self.top_level_terminal_callback()
            except Exception:
                logger.exception("Aggregator top-level terminal callback failed")

    @property
    def stats_file_path(self) -> Path:
        """Resolve manual Aggregator stats against the active runtime root."""
        return Path(system_config.data_dir) / "aggregator_stats.json"
    
    async def _load_stats(self) -> None:
        """Load persisted stats from file."""
        if self.stats_file_path.exists():
            try:
                async with aiofiles.open(self.stats_file_path, 'r', encoding='utf-8') as f:
                    content = await f.read()
                    if content.strip():
                        stats = json.loads(content)
                        self.total_submissions = stats.get("total_submissions", 0)
                        self.total_acceptances = stats.get("total_acceptances", 0)
                        self.total_rejections = stats.get("total_rejections", 0)
                        self.cleanup_reviews_performed = stats.get("cleanup_reviews_performed", 0)
                        self.removals_proposed = stats.get("removals_proposed", 0)
                        self.removals_executed = stats.get("removals_executed", 0)
                        logger.info(f"Loaded persisted stats: {self.total_acceptances} acceptances, {self.total_rejections} rejections")
            except Exception as e:
                logger.error(f"Failed to load stats: {e}")
    
    async def _save_stats(self) -> None:
        """Save current stats to file."""
        stats = {
            "total_submissions": self.total_submissions,
            "total_acceptances": self.total_acceptances,
            "total_rejections": self.total_rejections,
            "cleanup_reviews_performed": self.cleanup_reviews_performed,
            "removals_proposed": self.removals_proposed,
            "removals_executed": self.removals_executed
        }
        try:
            self.stats_file_path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(atomic_write_text, self.stats_file_path, json.dumps(stats, indent=2))
            logger.debug("Saved stats to file")
        except Exception as e:
            logger.error(f"Failed to save stats: {e}")

    def _should_use_single_model_mode(
        self,
        submitter_configs: List[SubmitterConfig],
        validator_model: str,
        validator_provider: str,
        loaded_models: List[str],
    ) -> bool:
        """
        Decide whether same-model aggregator roles must run sequentially.

        Only one local LM Studio model serving every role runs them one at a
        time. Multiple loaded LM Studio `:#` siblings of that model provide safe
        submitter fan-out capacity, and every other provider (OpenRouter, vLLM,
        cloud subscriptions, OpenAI-compatible endpoints) serves parallel calls,
        so those roles keep the parallel workflow even on one shared model.
        """
        all_models = [sc.model_id for sc in submitter_configs] + [validator_model]
        if len(set(all_models)) != 1:
            return False

        all_lm_studio = (
            validator_provider == "lm_studio"
            and all(sc.provider == "lm_studio" for sc in submitter_configs)
        )
        if not all_lm_studio:
            return False

        sibling_count = lm_studio_client.count_sibling_instances_from_loaded(validator_model, loaded_models)
        if sibling_count > 1:
            logger.info(
                "Single configured LM Studio model '%s' has %s loaded same-base instances; "
                "using parallel submitter workflow with instance sharing.",
                redact_log_text(validator_model, 160),
                sibling_count,
            )
            return False

        return True
    
    async def initialize(
        self,
        user_prompt: str,
        submitter_configs: List[SubmitterConfig],
        validator_model: str,
        user_files: List[str],
        skip_stats_load: bool = False,
        validator_context_window: Optional[int] = None,
        validator_max_tokens: Optional[int] = None,
        validator_provider: str = "lm_studio",
        validator_openrouter_provider: Optional[str] = None,
        validator_openrouter_reasoning_effort: str = "auto",
        validator_lm_studio_fallback: Optional[str] = None,
        validator_supercharge_enabled: bool = False,
        validator_supercharge_acceptance_depth: int = DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
        validator_temperature: Optional[float] = None,
        validator_max_call_seconds: Optional[int] = None,
        creativity_emphasis_boost_enabled: bool = False,
        enable_cleanup_review: bool = True,
        enable_wolfram_tool: bool = True,
        max_total_acceptances: Optional[int] = None,
        acceptance_count_offset: int = 0,
        acceptance_cap_callback: Optional[Callable[[int], Any]] = None,
        allow_trusted_context_files: bool = False,
        trusted_context_texts: Optional[Dict[str, str]] = None,
        proof_database_store: Optional[Any] = None,
        proof_context_requesting_run_id: str = "",
        local_rejection_log_dir: Optional[str] = None,
        solution_path_manager: Optional[Any] = None,
        solution_path_acceptance_count_owner: bool = True,
        local_rejection_log_template: Optional[str] = None,
        reset_local_rejection_logs_on_start: bool = False,
        assistant_workflow_mode_override: Optional[str] = None,
        completion_review_guidance_provider: Optional[
            Callable[[], Awaitable[Sequence[str]]]
        ] = None,
    ) -> None:
        """
        Initialize the coordinator with configuration.
        
        Args:
            user_prompt: User's prompt
            submitter_configs: Per-submitter configurations (1-10 submitters, each with own model/context)
            validator_model: Model for validator
            user_files: Paths to user-uploaded files
            skip_stats_load: If True, don't load stats from file (for autonomous mode)
            validator_context_window: Optional context window override for validator
            validator_max_tokens: Optional max output tokens override for validator
            validator_provider: Provider for validator ("lm_studio" or "openrouter")
            validator_openrouter_provider: OpenRouter host provider for validator (e.g., "Anthropic")
            validator_openrouter_reasoning_effort: OpenRouter reasoning effort for validator
            validator_lm_studio_fallback: Local fallback (LM Studio model or `vllm::<model>`) for a non-LM-Studio validator
            validator_supercharge_enabled: Whether validator answers should use Supercharge
            validator_supercharge_acceptance_depth: Accepted answers a Supercharged validator call collects
            validator_temperature: Validator temperature (None sends the provider default)
            validator_max_call_seconds: Validator Max call time in seconds (None never stops a call)
            creativity_emphasis_boost_enabled: Whether every fifth submitter turn gets the creativity emphasis prompt
            max_total_acceptances: Optional hard cap for accepted submissions, including offset
            acceptance_count_offset: Existing acceptances before this coordinator run
            acceptance_cap_callback: Async callback fired when the cap is reached
            allow_trusted_context_files: Allow internal callers to pass data-root files as context
            trusted_context_texts: Internal caller-provided context blocks that
                have already been sanitized and do not need file reads
            proof_database_store: Optional proof DB for verified-proof prompt
                injection. Manual top-level Aggregator leaves this unset so
                cleared/archived proofs cannot leak into new runs.
            proof_context_requesting_run_id: Stable owning-run ID used only to
                filter model-visible proof context.
            local_rejection_log_dir: Optional directory for submitter rejection
                logs. Internal child aggregators use this to avoid sharing the
                manual Aggregator rejection files.
            solution_path_acceptance_count_owner: Whether this coordinator may
                advance the shared path activation count. Autonomous child
                aggregators receive the manager for context/proposals while
                the autonomous parent remains the sole count owner.
            local_rejection_log_template: Optional filename template containing
                ``{submitter_id}``.
            reset_local_rejection_logs_on_start: Clear the scoped local
                rejection files before loading them.
            completion_review_guidance_provider: Returns the parent workflow's
                completion-review feedback (whole entries, oldest first). Every
                submitter prompt reads it afresh.
        """
        logger.info("Initializing coordinator...")
        
        # Store cleanup review toggle
        self.enable_cleanup_review = enable_cleanup_review
        self.creativity_emphasis_boost_enabled = creativity_emphasis_boost_enabled
        self.max_total_acceptances = max_total_acceptances
        self.acceptance_count_offset = max(0, acceptance_count_offset)
        self.acceptance_cap_callback = acceptance_cap_callback
        self._completion_review_guidance_provider = completion_review_guidance_provider
        self._acceptance_cap_reached = False
        self._individual_validations_pending = 0
        self.validator_contract_failures = 0
        self._contract_restored_ids = set()
        self.disabled_submitter_ids = set()
        self.solution_path_manager = solution_path_manager
        self.solution_path_acceptance_count_owner = solution_path_acceptance_count_owner
        self.proof_database_store = proof_database_store
        self.proof_context_requesting_run_id = proof_context_requesting_run_id
        self.persist_event_log = not skip_stats_load
        
        # Validate submitter count
        num_submitters = len(submitter_configs)
        if not (system_config.min_submitters <= num_submitters <= system_config.max_submitters):
            raise ValueError(
                f"Submitter count must be {system_config.min_submitters}-{system_config.max_submitters}, "
                f"got {num_submitters}"
            )
        
        # Store configurations
        self.submitter_configs = submitter_configs
        self.validator_model = validator_model
        self.validator_provider = validator_provider
        self.validator_openrouter_provider = validator_openrouter_provider
        self.validator_openrouter_reasoning_effort = validator_openrouter_reasoning_effort
        self.validator_lm_studio_fallback = validator_lm_studio_fallback
        self.validator_supercharge_enabled = validator_supercharge_enabled
        self.validator_supercharge_acceptance_depth = validator_supercharge_acceptance_depth
        self.validator_temperature = validator_temperature
        self.validator_max_call_seconds = validator_max_call_seconds
        
        # Override validator context window if provided
        if validator_context_window is not None:
            rag_config.validator_context_window = validator_context_window
        if validator_max_tokens is not None:
            rag_config.validator_max_output_tokens = validator_max_tokens
        
        # Use the first submitter's context window for the shared RAG config (for compatibility)
        # Each submitter will use its own context window when generating
        if submitter_configs:
            rag_config.submitter_context_window = submitter_configs[0].context_window
            rag_config.submitter_max_output_tokens = submitter_configs[0].max_output_tokens
        
        # CRITICAL: Also update context_allocator's instance variables
        # (it caches rag_config values at initialization and doesn't auto-update)
        from backend.aggregator.core.context_allocator import context_allocator
        final_submitter_context = submitter_configs[0].context_window if submitter_configs else rag_config.submitter_context_window
        final_validator_context = validator_context_window if validator_context_window is not None else rag_config.validator_context_window
        final_submitter_max_output = submitter_configs[0].max_output_tokens if submitter_configs else rag_config.submitter_max_output_tokens
        final_validator_max_output = validator_max_tokens if validator_max_tokens is not None else rag_config.validator_max_output_tokens
        self.validator_context_window = final_validator_context
        self.validator_max_tokens = final_validator_max_output
        context_allocator.set_context_windows(final_submitter_context, final_validator_context, final_submitter_max_output, final_validator_max_output)
        
        # Log currently loaded models for diagnostics and same-base instance scheduling.
        loaded_models = await lm_studio_client.get_loaded_models()
        logger.info(f"Currently loaded models: {loaded_models}")

        # CRITICAL: Detect single-model mode: every role on one LM Studio model with
        # no loaded same-base `:#` siblings. Other providers always run in parallel.
        # Boost routing is INDEPENDENT of this decision and does NOT affect concurrency
        # Single-model mode prevents queue overflow when all agents share the same LM Studio server
        # Boost can route calls to OpenRouter even in single-model mode (if enabled)
        self.single_model_mode = self._should_use_single_model_mode(
            submitter_configs,
            validator_model,
            validator_provider,
            loaded_models,
        )
        
        if self.single_model_mode:
            logger.info(
                "Single-model mode ENABLED: All %s submitters and validator use '%s'. "
                "Submitters will run sequentially then validator processes all.",
                num_submitters,
                redact_log_text(validator_model, 160),
            )
        else:
            submitter_models = [redact_log_text(sc.model_id, 160) for sc in submitter_configs]
            logger.info(
                "Multi-model mode: %s submitters with models %s run in parallel, validator (%s) runs independently.",
                num_submitters,
                submitter_models,
                redact_log_text(validator_model, 160),
            )
        
        # Log boost status if enabled (for transparency)
        from backend.shared.boost_manager import boost_manager
        if boost_manager.boost_config and boost_manager.boost_config.enabled:
            logger.info(
                "Boost mode ACTIVE: Will route selected tasks to %s. "
                "This does NOT affect parallel execution mode.",
                redact_log_text(boost_manager.boost_config.boost_model_id, 160),
            )
        
        # CRITICAL: Warn user about potential context mismatches
        # LM Studio may not load models with requested context - this causes silent failures
        context_info = "\n".join([
            f"  - Submitter {sc.submitter_id}: {redact_log_text(sc.context_window, 40)} tokens (model: {redact_log_text(sc.model_id, 160)})"
            for sc in submitter_configs
        ])
        logger.info(
            "Context window configuration:\n%s\n  - Validator: %s tokens (model: %s)",
            context_info,
            redact_log_text(final_validator_context, 40),
            redact_log_text(validator_model, 160),
        )
        
        # Initialize shared training memory
        await shared_training_memory.initialize()
        
        # Load persisted stats and event log (unless skipped for autonomous mode)
        if not skip_stats_load:
            await self._load_stats()
            
            # CRITICAL: Clear RAG for manual mode to prevent cross-contamination
            # from autonomous brainstorm content that may have been loaded in a prior session
            logger.info("Clearing RAG for fresh Part 1 aggregator session...")
            await rag_manager.clear_all_documents_async()
            logger.info("RAG cleared successfully for Part 1 aggregator")
            await self._rebuild_shared_training_rag_after_cleanup()
            logger.info("Persisted Part 1 accepted submissions re-indexed after RAG clear")
        else:
            logger.info("Skipping stats load (autonomous mode - starting fresh)")
            # Reset stats to 0 for autonomous brainstorm
            self.total_submissions = 0
            self.total_acceptances = 0
            self.total_rejections = 0
            self.cleanup_reviews_performed = 0
            self.removals_proposed = 0
            self.removals_executed = 0
            # NOTE: For autonomous mode, RAG cleanup is handled by AutonomousCoordinator
            # to ensure proper isolation of brainstorm databases
        if self.persist_event_log:
            await event_log.initialize()
        
        # Load user files into RAG system
        user_files_content = {}
        for file_ref in user_files:
            path = _resolve_uploaded_user_file(
                file_ref,
                allow_trusted_context_files=allow_trusted_context_files,
            )
            if path is None:
                continue
            if path.exists():
                # Add to RAG system with all 4 chunk configs
                await rag_manager.add_document(
                    str(path),
                    chunk_sizes=rag_config.submitter_chunk_intervals,
                    is_user_file=True
                )
                # Also load content for potential direct injection (async to avoid blocking)
                # codeql[py/path-injection]: path is resolved by _resolve_uploaded_user_file within uploads/data roots.
                async with aiofiles.open(path, 'r', encoding='utf-8') as f:
                    user_files_content[path.name] = await f.read()
                logger.info("Loaded user file: %s", redact_log_text(path.name, 120))

        for source_name, content in (trusted_context_texts or {}).items():
            safe_source_name = str(source_name or "").strip()
            if not safe_source_name:
                continue
            text_content = str(content or "").strip()
            if not text_content:
                continue
            user_files_content[safe_source_name] = text_content
            await rag_manager.add_text(
                text_content,
                safe_source_name,
                chunk_sizes=rag_config.submitter_chunk_intervals,
                is_permanent=False,
            )
            logger.info("Loaded trusted context text (%d characters)", len(text_content))
        
        # Create submitter agents from configs (1-10 submitters with individual settings)
        self.submitters = []
        for config in submitter_configs:
            submitter = SubmitterAgent(
                submitter_id=config.submitter_id,
                model_name=config.model_id,
                user_prompt=user_prompt,
                user_files_content=user_files_content,
                websocket_broadcaster=self.websocket_broadcaster,
                context_window=config.context_window,
                max_output_tokens=config.max_output_tokens,
                coordinator=self,
                creativity_emphasis_boost_enabled=self.creativity_emphasis_boost_enabled,
                proof_database_store=proof_database_store,
                proof_context_requesting_run_id=proof_context_requesting_run_id,
                local_rejection_log_dir=local_rejection_log_dir,
                local_rejection_log_template=local_rejection_log_template,
                reset_local_rejection_log_on_initialize=reset_local_rejection_logs_on_start,
                assistant_workflow_mode_override=assistant_workflow_mode_override,
                solution_path_manager=solution_path_manager,
                enable_wolfram_tool=enable_wolfram_tool,
            )
            await submitter.initialize()
            # Set callback to add submissions to queue
            submitter.set_submission_callback(self.add_submission_to_queue)
            # Set task tracking callback for workflow panel integration
            submitter.set_task_tracking_callback(self._handle_task_event)
            self.submitters.append(submitter)
            
            # Configure API client manager for this submitter (OpenRouter/LM Studio routing)
            api_client_manager.configure_role(
                role_id=f"aggregator_submitter_{config.submitter_id}",
                config=ModelConfig(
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
            )
            logger.info(
                "Created Submitter %s: model=%s, provider=%s, context=%s",
                config.submitter_id,
                redact_log_text(config.model_id, 160),
                redact_log_text(config.provider, 80),
                config.context_window,
            )
        
        # Create validator agent
        self.validator = ValidatorAgent(
            model_name=validator_model,
            user_prompt=user_prompt,
            user_files_content=user_files_content,
            websocket_broadcaster=self.websocket_broadcaster,
            proof_database_store=proof_database_store,
            proof_context_requesting_run_id=proof_context_requesting_run_id,
            solution_path_manager=solution_path_manager,
        )
        self.validator.coordinator = self
        await self.validator.initialize()
        # Set task tracking callback for workflow panel integration
        self.validator.set_task_tracking_callback(self._handle_task_event)
        
        # Configure API client manager for validator (OpenRouter/LM Studio routing)
        api_client_manager.configure_role(
            role_id="aggregator_validator",
            config=ModelConfig(
                provider=validator_provider,
                model_id=validator_model,
                openrouter_provider=validator_openrouter_provider,
                openrouter_reasoning_effort=validator_openrouter_reasoning_effort,
                lm_studio_fallback_id=validator_lm_studio_fallback,
                context_window=final_validator_context,
                max_output_tokens=final_validator_max_output,
                supercharge_enabled=validator_supercharge_enabled,
                supercharge_acceptance_depth=validator_supercharge_acceptance_depth,
                temperature=validator_temperature,
                max_call_seconds=validator_max_call_seconds,
            )
        )
        logger.info(
            "Created Validator: model=%s, provider=%s",
            redact_log_text(validator_model, 160),
            redact_log_text(validator_provider, 80),
        )
        
        # Set up re-chunking callback
        if not self._rechunk_callback_set:
            shared_training_memory.set_rechunk_callback(self._on_training_update)
            self._rechunk_callback_set = True
        
        logger.info(f"Coordinator initialized successfully with {num_submitters} submitters")
        
        # Initialize workflow predictions
        await self.refresh_workflow_predictions()
    
    async def refresh_workflow_predictions(self) -> None:
        """Refresh workflow predictions based on actual agent state."""
        try:
            from backend.shared.boost_manager import boost_manager
            
            # Get actual sequence counters from agents
            submitter_sequences = {}
            for i, agent in enumerate(self.submitters):
                submitter_sequences[i + 1] = agent.task_sequence
            
            validator_sequence = self.validator.task_sequence if self.validator else 0
            
            # Build workflow tasks based on actual agent sequences
            tasks = []
            num_submitters = len(self.submitter_configs)
            cycle_length = num_submitters + 1
            
            # Copy sequences for prediction
            sub_seqs = dict(submitter_sequences)
            val_seq = validator_sequence
            
            for i in range(20):
                position_in_cycle = i % cycle_length
                
                if position_in_cycle < num_submitters:
                    submitter_id = position_in_cycle + 1
                    seq = sub_seqs.get(submitter_id, 0)
                    task_id = f"agg_sub{submitter_id}_{seq:03d}"
                    role = f"Submitter {submitter_id}" + (" (Main Submitter)" if submitter_id == 1 else "")
                    sub_seqs[submitter_id] = seq + 1
                else:
                    task_id = f"agg_val_{val_seq:03d}"
                    role = "Validator"
                    val_seq += 1
                
                tasks.append(WorkflowTask(
                    task_id=task_id,
                    sequence_number=i + 1,
                    role=role,
                    mode=None,
                    provider="lm_studio",
                    using_boost=boost_manager.should_use_boost(task_id)
                ))
            
            self.workflow_tasks = tasks
            
            # Broadcast workflow update
            if self.websocket_broadcaster:
                await self.websocket_broadcaster("workflow_updated", {
                    "tasks": [task.model_dump() for task in self.workflow_tasks],
                    "mode": "aggregator"
                })
            
            logger.debug(f"Refreshed workflow predictions: {len(self.workflow_tasks)} tasks")
        except Exception as e:
            logger.error(f"Failed to refresh workflow predictions: {e}")
    
    async def get_next_task(self) -> Optional[WorkflowTask]:
        """Get the next task in the workflow queue."""
        for task in self.workflow_tasks:
            if not task.completed and task.task_id not in self.completed_task_ids:
                return task
        return None
    
    async def mark_task_completed(self, task_id: str) -> None:
        """Mark a task as completed."""
        self.completed_task_ids.add(task_id)
        self.current_task_sequence += 1
        
        # Update task in workflow list
        for task in self.workflow_tasks:
            if task.task_id == task_id:
                task.completed = True
                task.active = False
                break
        
        # Broadcast task completion
        if self.websocket_broadcaster:
            await self.websocket_broadcaster("task_completed", {
                "task_id": task_id,
                "sequence": self.current_task_sequence
            })
        
        # Refresh predictions after each completion to keep workflow panel updated
        await self.refresh_workflow_predictions()
    
    def _handle_task_event(self, event_type: str, task_id: str) -> None:
        """
        Handle task events from submitters and validator.
        Called synchronously by agents; schedules async work on event loop.
        
        Args:
            event_type: "started" or "completed"
            task_id: The task ID (e.g., "agg_sub1_001", "agg_val_002")
        """
        if event_type == "started":
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(self.mark_task_started(task_id))
                else:
                    loop.run_until_complete(self.mark_task_started(task_id))
            except Exception as e:
                logger.debug(f"Could not mark task started: {e}")
        elif event_type == "completed":
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(self.mark_task_completed(task_id))
                else:
                    loop.run_until_complete(self.mark_task_completed(task_id))
            except Exception as e:
                logger.debug(f"Could not mark task completed: {e}")
    
    async def mark_task_started(self, task_id: str) -> None:
        """Mark a task as actively running."""
        self.current_task_id = task_id
        
        # Update task in workflow list
        for task in self.workflow_tasks:
            if task.task_id == task_id:
                task.active = True
            else:
                task.active = False
        
        # Broadcast task start
        if self.websocket_broadcaster:
            await self.websocket_broadcaster("task_started", {
                "task_id": task_id
            })
    
    async def _check_and_update_pause_state(self) -> None:
        """Check queue size and update submitter pause state."""
        queue_size = await queue_manager.size()
        
        # Pause if queue >= 10, resume if < 10
        should_pause = queue_size >= system_config.queue_overflow_threshold
        
        if should_pause != self.should_pause_submitters:
            self.should_pause_submitters = should_pause
            if should_pause:
                logger.info(f"Queue size ({queue_size}) >= threshold ({system_config.queue_overflow_threshold}). Pausing submitters.")
                await self._broadcast("submitters_paused", {
                    "queue_size": queue_size,
                    "threshold": system_config.queue_overflow_threshold
                })
            else:
                logger.info(f"Queue size ({queue_size}) < threshold ({system_config.queue_overflow_threshold}). Resuming submitters.")
                await self._broadcast("submitters_resumed", {
                    "queue_size": queue_size
                })
    
    def submitter_temperature_variant(self, submitter_id: int) -> int:
        """Spread copy of a submitter among running submitters on the same model (0 for the first).

        Disabled lanes no longer run side by side, so they do not count.
        """
        return duplicate_variants(
            (config.submitter_id, config)
            for config in self.submitter_configs
            if config.submitter_id not in self.disabled_submitter_ids
        ).get(submitter_id, 0)

    async def should_pause_submitter(self, submitter_id: int) -> bool:
        """
        Per-submitter fairness gate.
        
        Returns True if:
          - the global queue-overflow pause is active (queue >= queue_overflow_threshold), OR
          - this specific submitter already has more than per_submitter_queue_threshold
            of its own submissions waiting in the queue.
        
        The per-submitter cap is skipped when only one submitter is configured
        (no one else to be fair to - the global cap alone governs throughput).
        """
        if self.should_pause_submitters:
            return True
        if len(self.submitters) <= 1:
            return False
        own_count = await queue_manager.count_for_submitter(submitter_id)
        return own_count > system_config.per_submitter_queue_threshold
    
    async def start(self) -> None:
        """Start the aggregator system."""
        if self.is_running:
            logger.warning("Coordinator already running")
            return

        # A loop left alive by an earlier run must not validate beside this one.
        current_task = asyncio.current_task()
        for stale_task in (self._main_task, self._validator_task):
            if stale_task is not None and stale_task is not current_task and not stale_task.done():
                try:
                    await _cancel_and_drain_task(stale_task)
                except Exception as exc:
                    logger.warning("Earlier aggregator loop ended with an error: %s", exc)
        
        self.is_running = True
        self.fatal_error_message = None
        self.fatal_error_type = None
        self._consecutive_validator_contract_failures = 0
        logger.info("Starting coordinator...")
        
        try:
            free_model_manager.reset()
            await self.refresh_workflow_predictions()

            if self.single_model_mode:
                logger.info("Starting single-model workflow (sequential submitters + validator)")
                self._main_task = asyncio.create_task(self._single_model_workflow())
            else:
                logger.info("Starting multi-model workflow (parallel submitters)")
                for submitter in self.submitters:
                    await submitter.start()
                self._validator_task = asyncio.create_task(self._validator_loop())

            await self._broadcast("system_started", {"message": "Aggregator system started"})
            await self._add_persisted_event(
                "system_started",
                "Aggregator system started",
                {"single_model_mode": self.single_model_mode, "submitter_count": len(self.submitters)},
            )
            logger.info("Coordinator started successfully")
        except BaseException:
            self.is_running = False
            for submitter in self.submitters:
                try:
                    await submitter.stop()
                except Exception:
                    logger.exception("Failed to roll back submitter startup")
            for task in (self._main_task, self._validator_task):
                if task and not task.done():
                    await _cancel_and_drain_task(task)
            self._main_task = None
            self._validator_task = None
            raise
    
    @property
    def has_live_work(self) -> bool:
        """True while the aggregator is running or one of its own tasks is still alive."""
        return self.is_running or any(
            task is not None and not task.done()
            for task in (self._main_task, self._validator_task, self._rechunk_task)
        )

    async def _drain_proof_rescue(self) -> None:
        """Let verified proofs being saved by a stop finish before it returns."""
        task = self._proof_rescue_task
        if task is not None and not task.done():
            await asyncio.shield(task)

    async def stop(self) -> None:
        """Stop the aggregator system."""
        if not self.has_live_work:
            await self._drain_proof_rescue()
            self._notify_top_level_terminal()
            return
        
        self.is_running = False
        logger.info("Stopping coordinator...")
        
        if self.single_model_mode:
            # Single-model mode: Cancel main task
            if self._main_task:
                await _cancel_and_drain_task(self._main_task)
            self._main_task = None
        else:
            # Multi-model mode: Stop submitters and validator task
            for submitter in self.submitters:
                await submitter.stop()
            
            if self._validator_task:
                await _cancel_and_drain_task(self._validator_task)
            self._validator_task = None
        
        await self._drain_proof_rescue()

        # Cancel re-chunking task if running
        if self._rechunk_task and not self._rechunk_task.done():
            logger.info("Cancelling background re-chunking task...")
            await _cancel_and_drain_task(self._rechunk_task)
        self._rechunk_task = None

        # The queue manager is process-global. Clear it on stop so submissions
        # from a stopped mini-aggregator cannot be validated under a later phase.
        await queue_manager.clear()
        
        await self._broadcast("system_stopped", {"message": "Aggregator system stopped"})
        await self._add_persisted_event(
            "system_stopped",
            "Aggregator system stopped",
            {"total_acceptances": self.total_acceptances, "total_rejections": self.total_rejections},
        )
        logger.info("Coordinator stopped")
        self._notify_top_level_terminal()
    
    async def add_submission_to_queue(self, submission: Submission) -> None:
        """Add a submission to the queue (called by submitters)."""
        await queue_manager.enqueue(submission)
        self.total_submissions += 1
        creativity_emphasized = bool((submission.metadata or {}).get("creativity_emphasized"))
        await self._broadcast("new_submission", {
            "submission_id": submission.submission_id,
            "submitter_id": submission.submitter_id,
            "creativity_emphasized": creativity_emphasized,
            "queue_size": await queue_manager.size()
        })
        creativity_prefix = "(Creativity Emphasized) " if creativity_emphasized else ""
        await self._add_persisted_event(
            "new_submission",
            f"{creativity_prefix}New submission from Submitter {submission.submitter_id}",
            {
                "submission_id": submission.submission_id,
                "submitter_id": submission.submitter_id,
                "creativity_emphasized": creativity_emphasized,
            },
        )
    
    async def _validator_loop(self) -> None:
        """Main validator loop - continuously process queue with batch validation."""
        logger.info("Validator loop started - will run continuously until stopped (batch mode: up to 3)")
        iteration = 0
        in_flight_submissions = []
        
        while self.is_running:
            try:
                iteration += 1
                in_flight_submissions = []
                
                # Check queue size and update pause state BEFORE dequeuing (proactive pause)
                await self._check_and_update_pause_state()
                
                # Get batch of up to 3 submissions from queue
                submissions = await queue_manager.dequeue_batch(
                    max_count=self._validation_batch_limit()
                )
                in_flight_submissions = submissions

                if not submissions:
                    logger.debug(f"Validator iteration {iteration} - queue empty, waiting...")
                    await asyncio.sleep(1)
                    continue
                
                logger.info(
                    f"Validator iteration {iteration} - batch validating {len(submissions)} submissions: "
                    f"{[s.submission_id for s in submissions]}"
                )
                
                # Batch validate
                results = await self.validator.validate_batch(submissions)
                if not self.is_running or self.fatal_error_type:
                    logger.info("Skipping validator result processing after workflow stop/context overflow")
                    break
                in_flight_submissions = []
                self._note_validations_done(len(submissions))

                # Process results
                await self._process_validation_results(submissions, results)
                
                # Check and update pause state after validation batch
                await self._check_and_update_pause_state()
                
            except asyncio.CancelledError:
                logger.info(f"Validator loop cancelled at iteration {iteration}")
                break
            except ValidatorOutputContractError as e:
                restored = in_flight_submissions
                in_flight_submissions = []
                await self._restore_after_validator_contract_failure(restored, e)
            except BatchValidationInterruptedError as e:
                restored = in_flight_submissions
                in_flight_submissions = []
                await self._restore_after_batch_interruption(restored, e)
            except FreeModelExhaustedError as e:
                # All free models exhausted after retries - wait briefly and retry
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                logger.warning(f"Validator: all free models exhausted: {e}")
                route_fields = free_model_exhaustion_route_identity(
                    "aggregator_validator",
                    error=e,
                    workflow_mode=self._activity_workflow_mode(),
                )
                await self._broadcast("free_models_exhausted", merge_route_identity({
                    "role_id": "aggregator_validator",
                    "message": "All free models exhausted, waiting to retry",
                }, route_fields))
                await api_client_manager.emit_and_wait_for_retry(
                    merge_route_identity({
                        "provider": "openrouter",
                        "provider_label": "OpenRouter free models",
                        "role_id": "aggregator_validator",
                        "retry_after_seconds": 120,
                        "reason": "free_models_exhausted",
                    }, route_fields),
                    role_id="aggregator_validator",
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
            except RetryableProviderError as e:
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                logger.warning("Validator paused for retryable provider failure: %s", e)
                await api_client_manager.wait_for_retryable_provider_error(
                    e,
                    role_id="aggregator_validator",
                    should_stop=lambda: not self.is_running,
                )
            except ProviderRepairRequiredError as e:
                await self._handle_provider_repair_required(
                    e,
                    role_id="aggregator_validator",
                )
                break
            except ContextAllocationError as e:
                await self._handle_context_overflow(e, role_id="aggregator_validator")
                break
            except Exception as e:
                logger.error(f"Validator loop error on iteration {iteration}: {e}", exc_info=True)
                # Keep dequeued work: an unexpected error is not a decision.
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "unknown",
                        "provider_label": "Aggregator validator",
                        "role_id": "aggregator_validator",
                        "retry_attempt": iteration,
                        "retry_after_seconds": 2,
                        "reason": "workflow_retry",
                        "error_summary": str(e),
                    },
                    role_id="aggregator_validator",
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
        
        logger.warning(f"Validator loop EXITED after {iteration} iterations - is_running={self.is_running}")
    
    async def _single_model_workflow(self) -> None:
        """
        Round-based workflow for single-model mode.
        
        When submitter and validator use the same model, runs sequentially:
        1. All submitters generate submissions one by one (S1 → S2 → S3)
        2. Validator processes all queued submissions
        3. Repeat
        
        This prevents queue overflow that would occur from parallel tasks
        competing for the same model.
        """
        logger.info("Single-model workflow started - round-based sequential execution")
        round_number = 0
        in_flight_submissions = []
        # The configured role whose call is in flight, so a free-model wait that
        # carries no role of its own is still attributed to the real role.
        active_role_id = ""

        while self.is_running:
            try:
                round_number += 1
                in_flight_submissions = []
                logger.info(f"Single-model workflow: Starting round {round_number}")

                # Phase 1: Run all submitters sequentially
                submissions_generated = 0
                for i, submitter in enumerate(self.submitters, 1):
                    if not self.is_running:
                        break
                    if submitter.submitter_id in self.disabled_submitter_ids:
                        continue
                    # Queue backpressure: while restored or pending work holds the
                    # queue at its overflow threshold, validate it before adding more.
                    await self._check_and_update_pause_state()
                    if await self.should_pause_submitter(submitter.submitter_id):
                        logger.info(
                            f"Round {round_number}: Submitter {i} skipped while the queue drains"
                        )
                        continue

                    logger.debug(f"Round {round_number}: Submitter {i} generating...")
                    active_role_id = submitter.role_id
                    submission = await submitter._generate_submission()
                    
                    if submission:
                        await self.add_submission_to_queue(submission)
                        submissions_generated += 1
                        logger.info(
                            f"Round {round_number}: Submitter {i} generated submission "
                            f"{submission.submission_id}"
                        )
                    else:
                        logger.debug(f"Round {round_number}: Submitter {i} returned None")
                
                if not self.is_running:
                    break
                
                logger.info(
                    f"Round {round_number}: All submitters complete, "
                    f"{submissions_generated} submissions queued. Starting validation..."
                )
                
                # Phase 2: Validate all queued submissions using batch validation (up to 3 at once)
                validations_done = 0
                while self.is_running:
                    # Check queue size and update pause state BEFORE dequeuing (proactive pause)
                    await self._check_and_update_pause_state()
                    
                    submissions = await queue_manager.dequeue_batch(
                        max_count=self._validation_batch_limit()
                    )
                    in_flight_submissions = submissions

                    if not submissions:
                        # Queue empty - move to next round
                        break
                    
                    logger.info(
                        f"Round {round_number}: Batch validating {len(submissions)} submissions: "
                        f"{[s.submission_id for s in submissions]}"
                    )
                    
                    active_role_id = self.validator.role_id
                    results = await self.validator.validate_batch(submissions)
                    validations_done += len(submissions)
                    if not self.is_running or self.fatal_error_type:
                        logger.info("Skipping single-model validator result processing after workflow stop/context overflow")
                        break
                    in_flight_submissions = []
                    self._note_validations_done(len(submissions))

                    await self._process_validation_results(submissions, results)
                
                # Check and update pause state after validation batch
                await self._check_and_update_pause_state()
                
                logger.info(
                    f"Round {round_number} complete: {submissions_generated} generated, "
                    f"{validations_done} validated"
                )
                
                # Brief delay between rounds
                await asyncio.sleep(1)
                
            except asyncio.CancelledError:
                logger.info(f"Single-model workflow cancelled at round {round_number}")
                break
            except ValidatorOutputContractError as e:
                restored = in_flight_submissions
                in_flight_submissions = []
                await self._restore_after_validator_contract_failure(restored, e)
            except BatchValidationInterruptedError as e:
                restored = in_flight_submissions
                in_flight_submissions = []
                await self._restore_after_batch_interruption(restored, e)
            except FreeModelExhaustedError as e:
                # All free models exhausted after retries - wait briefly and retry
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                logger.warning(f"Single-model workflow: all free models exhausted: {e}")
                route_fields = free_model_exhaustion_route_identity(
                    active_role_id or "aggregator_single_model",
                    error=e,
                    display_role_id="aggregator_single_model",
                    workflow_mode=self._activity_workflow_mode(),
                )
                await self._broadcast("free_models_exhausted", merge_route_identity({
                    "role_id": "aggregator_single_model",
                    "message": "All free models exhausted, waiting to retry",
                }, route_fields))
                await api_client_manager.emit_and_wait_for_retry(
                    merge_route_identity({
                        "provider": "openrouter",
                        "provider_label": "OpenRouter free models",
                        "role_id": "aggregator_single_model",
                        "retry_after_seconds": 120,
                        "reason": "free_models_exhausted",
                    }, route_fields),
                    role_id="aggregator_single_model",
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
            except RetryableProviderError as e:
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                logger.warning("Single-model workflow paused for retryable provider failure: %s", e)
                await api_client_manager.wait_for_retryable_provider_error(
                    e,
                    role_id="aggregator_single_model",
                    should_stop=lambda: not self.is_running,
                )
            except ProviderRepairRequiredError as e:
                await self._handle_provider_repair_required(
                    e,
                    role_id="aggregator_single_model",
                )
                break
            except ContextAllocationError as e:
                await self._handle_context_overflow(e, role_id="aggregator_single_model")
                break
            except Exception as e:
                logger.error(f"Single-model workflow error at round {round_number}: {e}", exc_info=True)
                # Keep dequeued work: an unexpected error is not a decision.
                await queue_manager.prepend_batch(in_flight_submissions)
                in_flight_submissions = []
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "unknown",
                        "provider_label": "Aggregator single-model workflow",
                        "role_id": "aggregator_single_model",
                        "retry_attempt": round_number,
                        "retry_after_seconds": 5,
                        "reason": "workflow_retry",
                        "error_summary": str(e),
                    },
                    role_id="aggregator_single_model",
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
        
        logger.warning(f"Single-model workflow EXITED after {round_number} rounds")
    
    def _validation_batch_limit(self) -> int:
        """Batch up to 3 submissions unless restored submissions need single validation."""
        return 1 if self._individual_validations_pending > 0 else 3

    def _note_validations_done(self, count: int) -> None:
        """Record a successful validation call (decisions were produced)."""
        self._individual_validations_pending = max(
            0, self._individual_validations_pending - count
        )
        self._consecutive_validator_contract_failures = 0

    async def _requeue_restored_submissions(self, submissions: List[Submission]) -> bool:
        """Put submissions that received no decision back in the queue.

        On a first restore the submissions go back to the front of the queue in
        order and are validated one at a time, which has no multi-decision
        contract and sees each earlier acceptance before judging the next one. A
        single submission restored again goes to the back of the queue, so the
        submissions behind it are validated in between and one reply the
        validator cannot produce never halts the queue. Requeueing is never
        capped. Returns True when the submission was moved to the back.
        """
        rotate = len(submissions) == 1 and submissions[0].submission_id in self._contract_restored_ids
        if rotate:
            await queue_manager.enqueue(submissions[0])
        else:
            await queue_manager.prepend_batch(submissions)
            self._individual_validations_pending = max(
                self._individual_validations_pending, len(submissions)
            )
            self._contract_restored_ids.update(
                submission.submission_id for submission in submissions
            )
        return rotate

    @staticmethod
    def _restored_submissions_next_step(count: int, rotate: bool) -> str:
        if rotate:
            return (
                "this submission failed again, so it moved to the back of the queue and the "
                "submissions behind it are validated first."
            )
        if count == 1:
            return "this submission is back at the front of the queue and will be validated again."
        return (
            f"these {count} submissions are back in the queue and will be validated "
            "one at a time."
        )

    def _validator_route_fields(self) -> Dict[str, Any]:
        try:
            return api_client_manager.route_identity_for_role(
                "aggregator_validator",
                workflow_mode=self._activity_workflow_mode(),
                model=self.validator_model or "",
                provider=self.validator_provider or "",
            )
        except Exception as exc:  # Route naming must never block requeueing.
            logger.debug("Validator activity route identity unavailable: %s", exc)
            return {}

    def _activity_scope_fields(self) -> Dict[str, Any]:
        """Run/source scope known to this coordinator for its operational activity."""
        scope: Dict[str, Any] = {}
        # Only a brainstorm database or the manual accepted-submissions database
        # names a real source; topic/title exploration children have none.
        try:
            stem = Path(shared_training_memory.file_path).stem
        except Exception:
            stem = ""
        if stem.startswith("brainstorm_") or stem == "rag_shared_training":
            scope["source_id"] = self._brainstorm_context_source_id()
        if self.proof_context_requesting_run_id:
            scope["run_id"] = self.proof_context_requesting_run_id
        return scope

    async def _publish_validator_operational_event(
        self,
        event: str,
        payload: Dict[str, Any],
        route_fields: Dict[str, Any],
    ) -> None:
        """Publish one operational validator activity item with its own identity."""
        payload = merge_route_identity(
            {
                **payload,
                **self._activity_scope_fields(),
                "event_id": f"{event}:{uuid.uuid4().hex}",
            },
            route_fields,
        )
        payload["message"] = with_route_identity(payload["message"], route_fields)
        payload = normalize_activity_payload(event, payload)
        await self._broadcast(event, payload)
        await self._add_persisted_event(event, payload["message"], payload)

    async def _restore_after_validator_contract_failure(
        self,
        submissions: List[Submission],
        error: ValidatorOutputContractError,
    ) -> None:
        """Restore submissions whose validator reply could not be used as decisions.

        The validator already made its one bounded repair attempt. No decision was
        made, so nothing is accepted or rejected and no submitter receives
        rejection feedback. The submissions are requeued (see
        ``_requeue_restored_submissions``). This is operational Live Activity,
        never a semantic rejection or a provider wait. From the second
        consecutive unusable reply (the count resets on any successful
        validation) the next try waits through the shared stop-aware backoff,
        so a validator that fails instantly cannot spin. Tries are never capped.
        """
        count = len(submissions)
        rotate = await self._requeue_restored_submissions(submissions)
        self.validator_contract_failures += 1
        self._consecutive_validator_contract_failures += 1
        message = (
            "Aggregator validator reply did not match its required JSON format "
            f"after one repair attempt ({str(error).rstrip('.')}). No decision was recorded "
            f"and no submitter is penalized; {self._restored_submissions_next_step(count, rotate)}"
        )
        logger.warning(
            "Validator reply unusable (%s); restored %d submissions: %s",
            error.stage,
            count,
            error,
        )
        route_fields = self._validator_route_fields()
        await self._publish_validator_operational_event(
            VALIDATOR_CONTRACT_EVENT,
            {
                "role_id": "aggregator_validator",
                "workflow_mode": self._activity_workflow_mode(),
                "submission_ids": [submission.submission_id for submission in submissions],
                "batch_size": count,
                "contract_stage": error.stage,
                "contract_fields": error.field_summary,
                "error_summary": str(error),
                "attempt": self.validator_contract_failures,
                "consecutive_failures": self._consecutive_validator_contract_failures,
                "message": message,
                "activity_classification": "operational",
                "activity_category": "model_output",
                "activity_severity": "warning",
                "activity_outcome": "requeued",
                "requeue_position": "back" if rotate else "front",
            },
            route_fields,
        )
        await wait_after_repeated_contract_failure(
            "aggregator_validator",
            self._consecutive_validator_contract_failures,
            should_stop=lambda: not self.is_running,
            workflow_mode=self._activity_workflow_mode(),
        )

    async def _restore_after_batch_interruption(
        self,
        submissions: List[Submission],
        error: BatchValidationInterruptedError,
    ) -> None:
        """Restore a batch an internal error stopped before any decision.

        No model reply was judged, so this is neither a model-output contract
        failure, a provider error, nor a rejection. The submissions are requeued
        to be validated one at a time and the next try waits briefly through the
        shared stop-aware seam. Only the exception type is published; its text
        stays in the backend log.
        """
        count = len(submissions)
        rotate = await self._requeue_restored_submissions(submissions)
        message = (
            f"Aggregator batch validation stopped on an internal error ({error.error_type}) "
            "before any decision. This is not a model output format problem, a provider "
            "error, or a rejection; no decision was recorded and no submitter is penalized; "
            f"{self._restored_submissions_next_step(count, rotate)}"
        )
        logger.warning(
            "Batch validation interrupted (%s); restored %d submissions",
            error.error_type,
            count,
        )
        route_fields = self._validator_route_fields()
        await self._publish_validator_operational_event(
            VALIDATOR_BATCH_INTERRUPTED_EVENT,
            {
                "role_id": "aggregator_validator",
                "workflow_mode": self._activity_workflow_mode(),
                "submission_ids": [submission.submission_id for submission in submissions],
                "batch_size": count,
                "error_type": error.error_type,
                "message": message,
                "activity_classification": "operational",
                "activity_category": "internal",
                "activity_severity": "warning",
                "activity_outcome": "requeued",
                "requeue_position": "back" if rotate else "front",
            },
            route_fields,
        )
        if not self.is_running:
            return
        await api_client_manager.emit_and_wait_for_retry(
            merge_route_identity(
                {
                    "role_id": "aggregator_validator",
                    "workflow_mode": self._activity_workflow_mode(),
                    "retry_after_seconds": BATCH_INTERRUPTION_RETRY_SECONDS,
                    "retry_layer": "workflow",
                    "reason": VALIDATOR_BATCH_INTERRUPTED_EVENT,
                    "error_type": error.error_type,
                    "message": with_route_identity(
                        f"Batch validation stopped on an internal error ({error.error_type}); "
                        f"waiting {BATCH_INTERRUPTION_RETRY_SECONDS} seconds before validating "
                        "the restored submissions one at a time. This is not a provider error "
                        "and not a rejection.",
                        route_fields,
                    ),
                },
                route_fields,
            ),
            role_id="aggregator_validator",
            should_stop=lambda: not self.is_running,
        )

    async def _handle_acceptance(self, submission: Submission, result: ValidationResult) -> None:
        """Handle accepted submission."""
        next_total_acceptances = self.acceptance_count_offset + self.total_acceptances + 1
        if (
            self.max_total_acceptances is not None
            and next_total_acceptances > self.max_total_acceptances
        ):
            await self._handle_acceptance_cap_reached(
                self.acceptance_count_offset + self.total_acceptances
            )
            return

        self.total_acceptances += 1
        total_acceptances_with_offset = self.acceptance_count_offset + self.total_acceptances
        if (
            self.solution_path_manager is not None
            and self.solution_path_acceptance_count_owner
        ):
            from backend.shared.solution_path.integration import note_acceptances
            await note_acceptances(
                self.solution_path_manager, total_acceptances_with_offset
            )
        
        # Add to shared training
        await shared_training_memory.add_accepted_submission(submission.content)
        if isinstance(submission.metadata, dict):
            submission.metadata[_BRAINSTORM_ENTRY_ADDED] = True
        await self._register_brainstorm_proof(submission, accepted=True)
        
        # Notify submitter
        submitter = next((s for s in self.submitters if s.submitter_id == submission.submitter_id), None)
        if submitter:
            await submitter.handle_acceptance()
        
        # Get submitter config for model info
        submitter_config = self.submitter_configs[submission.submitter_id - 1] if submission.submitter_id <= len(self.submitter_configs) else None
        submitter_call = submission.metadata.get("llm_call", {}) if submission.metadata else {}
        validator_call = result.metadata.get("llm_call", {}) if result.metadata else {}
        configured_submitter_model = submitter_config.model_id if submitter_config else (submitter.model_name if submitter else "unknown")
        configured_submitter_provider = submitter_config.provider if submitter_config else ("openrouter" if submission.submitter_id == 11 else "lm_studio")
        actual_submitter_model = submitter_call.get("effective_model") or configured_submitter_model
        actual_submitter_provider = submitter_call.get("provider") or configured_submitter_provider
        actual_validator_model = validator_call.get("effective_model") or self.validator_model
        actual_validator_provider = validator_call.get("provider") or self.validator_provider
        creativity_emphasized = bool((submission.metadata or {}).get("creativity_emphasized"))
        
        # Broadcast
        await self._broadcast("submission_accepted", {
            "submission_id": submission.submission_id,
            "submitter_id": submission.submitter_id,
            "decision": "accept",
            "validator_feedback": result.reasoning,
            "validator_summary": result.summary,
            "creativity_emphasized": creativity_emphasized,
            "submitter_model": actual_submitter_model,
            "submitter_provider": actual_submitter_provider,
            "submitter_configured_model": configured_submitter_model,
            "submitter_configured_provider": configured_submitter_provider,
            "submitter_boosted": bool(submitter_call.get("boosted", False)),
            "submitter_boost_mode": submitter_call.get("boost_mode"),
            "content": submission.content,
            "reasoning": result.reasoning,
            "total_acceptances": self.total_acceptances,
            "validator_model": actual_validator_model,
            "validator_provider": actual_validator_provider,
            "validator_configured_model": self.validator_model,
            "validator_configured_provider": self.validator_provider,
            "validator_boosted": bool(validator_call.get("boosted", False)),
            "validator_boost_mode": validator_call.get("boost_mode"),
        })
        
        logger.info(f"Accepted submission from submitter {submission.submitter_id} (total: {self.total_acceptances})")
        
        # Log key event to persistent log
        creativity_prefix = "(Creativity Emphasized) " if creativity_emphasized else ""
        await self._add_persisted_event(
            "submission_accepted",
            f"{creativity_prefix}Submission from Submitter {submission.submitter_id} ACCEPTED (#{self.total_acceptances})",
            {
                "submission_id": submission.submission_id,
                "submitter_id": submission.submitter_id,
                "total_acceptances": self.total_acceptances,
                "creativity_emphasized": creativity_emphasized,
            }
        )
        
        # Save stats
        await self._save_stats()
        
        # Trigger cleanup review every 7 acceptances
        if self.enable_cleanup_review and self.total_acceptances % 7 == 0 and self.total_acceptances > 0:
            await self._perform_cleanup_review()

        if (
            self.max_total_acceptances is not None
            and total_acceptances_with_offset >= self.max_total_acceptances
        ):
            await self._handle_acceptance_cap_reached(total_acceptances_with_offset)

    async def _handle_acceptance_cap_reached(self, total_acceptances: int) -> None:
        """Stop accepting new work once an optional source-level cap is reached."""
        if self._acceptance_cap_reached:
            return

        self._acceptance_cap_reached = True
        self.is_running = False
        self._notify_top_level_terminal()

        logger.info(
            "Acceptance cap reached at %s total acceptances; stopping aggregator at source",
            total_acceptances,
        )

        await self._broadcast("acceptance_cap_reached", {
            "total_acceptances": total_acceptances,
            "max_total_acceptances": self.max_total_acceptances,
        })

        if self.acceptance_cap_callback:
            try:
                await self.acceptance_cap_callback(total_acceptances)
            except Exception as e:
                logger.error("Acceptance cap callback failed: %s", e, exc_info=True)

        current_task = asyncio.current_task()
        if (
            self._validator_task
            and self._validator_task is not current_task
            and not self._validator_task.done()
        ):
            await _cancel_and_drain_task(self._validator_task)
        for submitter in self.submitters:
            try:
                await submitter.stop()
            except Exception as e:
                logger.warning("Error stopping submitter after acceptance cap: %s", e)

        if self._main_task and self._main_task is not current_task and not self._main_task.done():
            self._main_task.cancel()

    async def get_completion_review_guidance(self) -> Tuple[str, ...]:
        """Return the parent workflow's current completion-review feedback."""
        if self._completion_review_guidance_provider is None:
            return ()
        return tuple(await self._completion_review_guidance_provider())

    def _brainstorm_proof_source_id(self) -> str:
        """Derive a stable proof source id from the active brainstorm database path."""
        try:
            stem = Path(shared_training_memory.file_path).stem
            if stem.startswith("brainstorm_"):
                return stem[len("brainstorm_"):] or stem
            return "manual_aggregator"
        except Exception:
            return "manual_aggregator"

    async def _register_brainstorm_proof(
        self,
        submission: Submission,
        *,
        accepted: bool,
        review: bool = True,
        source_id: str = "",
    ) -> None:
        """Store a Lean-verified brainstorm proof in the proof database.

        Lean accepted the proof, so it is kept and novelty-rated even when the
        Validator keeps the submission out of the brainstorm database. Only an
        accepted proof links to a ``brainstorm_submission_N`` entry.
        ``review=False`` stores it without a novelty review.
        """
        proof_payload = (submission.metadata or {}).get("brainstorm_lean_proof")
        if not isinstance(proof_payload, dict):
            return

        theorem_statement = str(proof_payload.get("theorem_statement") or "").strip()
        # Keep the exact checked bytes: the compile receipt hashes them, and
        # Lean's checked source always ends with a newline.
        lean_code = str(proof_payload.get("lean_code") or "")
        if not theorem_statement or not lean_code.strip():
            return

        if accepted:
            sequence = self.total_acceptances
            theorem_id = f"brainstorm_submission_{sequence}"
            verification_notes = "Lean 4 accepted this brainstorm proof before validator acceptance."
            proof_label = f"Brainstorm submission {sequence}"
        else:
            sequence = self.total_rejections
            theorem_id = f"brainstorm_rejected_{submission.submission_id}"
            verification_notes = (
                "Lean 4 accepted this brainstorm proof; the validator did not add it to the brainstorm."
            )
            proof_label = "Proof kept out of the brainstorm"

        try:
            from backend.autonomous.core.proof_registration import register_verified_lean_proof
            from backend.autonomous.memory.proof_database import manual_proof_database, proof_database

            attempts = [
                item if isinstance(item, ProofAttemptFeedback) else ProofAttemptFeedback.model_validate(item)
                for item in (proof_payload.get("attempts") or [])
            ]
            compile_receipt = (
                attempts[-1].compile_receipt
                if attempts and attempts[-1].compile_receipt
                else None
            )
            source_id = source_id or self._brainstorm_proof_source_id()
            scoped_proof_database = (
                manual_proof_database if source_id == "manual_aggregator" else proof_database
            )
            source_title = (self.validator.user_prompt if self.validator else "")[:300]
            registration_args = dict(
                proof_database=scoped_proof_database,
                user_prompt=self.validator.user_prompt if self.validator else "",
                theorem_statement=theorem_statement,
                lean_code=lean_code,
                validator_model=self.validator_model,
                validator_context=rag_config.validator_context_window,
                validator_max_tokens=rag_config.validator_max_output_tokens,
                task_id=(
                    f"agg_proof_novelty_{sequence:03d}"
                    if accepted
                    else f"agg_proof_novelty_rejected_{sequence:03d}"
                ),
                role_id="aggregator_validator",
                source_type="brainstorm",
                source_id=source_id,
                source_title=source_title,
                theorem_id=theorem_id,
                theorem_name=str(proof_payload.get("theorem_name") or ""),
                formal_sketch=str(proof_payload.get("formal_sketch") or ""),
                verification_notes=verification_notes,
                attempt_count=int(proof_payload.get("attempt_count") or len(attempts)),
                attempts=attempts,
                compile_receipt=compile_receipt,
                broadcast_fn=self._broadcast,
                base_event={
                    "source_type": "brainstorm",
                    "source_id": source_id,
                    "submission_id": submission.submission_id,
                    "submitter_id": submission.submitter_id,
                    "trigger": "brainstorm_inline",
                },
                proof_label=proof_label,
            )
            if accepted and review:
                registration = await register_verified_lean_proof(**registration_args)
            else:
                registration = await self._register_rejected_proof(registration_args, review=review)
            submission.metadata["proof_id"] = registration.record.proof_id
        except Exception as exc:
            logger.warning(
                "Lean brainstorm proof registration failed for submission %s: %s",
                submission.submission_id,
                exc,
                exc_info=True,
            )
    
    async def _register_rejected_proof(
        self, registration_args: Dict[str, Any], *, review: bool
    ) -> Any:
        """Register a verified proof that may not get a finished novelty review.

        A proof the brainstorm does not hold, or one whose acceptance a stop
        interrupted: without that review it is stored conservatively instead of
        being lost.
        """
        from backend.autonomous.core.proof_registration import register_verified_lean_proof

        if review:
            try:
                return await register_verified_lean_proof(**registration_args)
            except Exception as exc:
                logger.warning("Novelty review of a rejected Lean proof failed: %s", exc)
        for proof in await registration_args["proof_database"].get_all_proofs():
            if (
                proof.theorem_id == registration_args["theorem_id"]
                and proof.lean_code == registration_args["lean_code"]
            ):
                return SimpleNamespace(record=proof)
        return await register_verified_lean_proof(
            **registration_args,
            novelty_classification=(
                "not_novel",
                "The novelty review did not finish. This Lean-verified proof was "
                "stored conservatively as not_novel.",
            ),
        )

    async def _process_validation_results(
        self,
        submissions: List[Submission],
        results: List[ValidationResult],
    ) -> None:
        """Apply a batch's decisions in order.

        A stop or the acceptance cap can end the batch early. Verified proofs in
        the unhandled rest are still stored, since nothing else holds a copy.
        """
        pending = list(zip(submissions, results))
        try:
            while pending:
                submission, result = pending[0]
                if result.decision == "accept":
                    await self._handle_acceptance(submission, result)
                    # An acceptance the cap turned away stays pending, so its
                    # verified proof is still stored below.
                    if (
                        (submission.metadata or {}).get(_BRAINSTORM_ENTRY_ADDED)
                        or not self._acceptance_cap_reached
                    ):
                        pending.pop(0)
                    if self._acceptance_cap_reached:
                        break
                else:
                    await self._handle_rejection(submission, result)
                    pending.pop(0)
        finally:
            unhandled = [
                submission
                for submission, _result in pending
                if (submission.metadata or {}).get("brainstorm_lean_proof")
                and not (submission.metadata or {}).get("proof_id")
            ]
            if unhandled:
                # Shielded and kept: a stop cancels this loop, not the saving.
                # The source is fixed now: the parent switches it after a stop.
                self._proof_rescue_task = asyncio.create_task(
                    self._store_unreviewed_proofs(unhandled, self._brainstorm_proof_source_id())
                )
                await asyncio.shield(self._proof_rescue_task)

    async def _store_unreviewed_proofs(
        self, submissions: List[Submission], source_id: str
    ) -> None:
        for submission in submissions:
            # A stop during an acceptance leaves the entry in the brainstorm
            # without its proof record: store it linked to that entry.
            await self._register_brainstorm_proof(
                submission,
                accepted=bool((submission.metadata or {}).get(_BRAINSTORM_ENTRY_ADDED)),
                review=False,
                source_id=source_id,
            )

    async def _handle_rejection(self, submission: Submission, result: ValidationResult) -> None:
        """Handle rejected submission."""
        self.total_rejections += 1
        
        # Notify submitter (stores last 5 rejections in local memory)
        submitter = next((s for s in self.submitters if s.submitter_id == submission.submitter_id), None)
        if submitter:
            await submitter.handle_rejection(result.summary, submission.content)
        
        # Get submitter config for model info
        submitter_config = self.submitter_configs[submission.submitter_id - 1] if submission.submitter_id <= len(self.submitter_configs) else None
        submitter_call = submission.metadata.get("llm_call", {}) if submission.metadata else {}
        validator_call = result.metadata.get("llm_call", {}) if result.metadata else {}
        configured_submitter_model = submitter_config.model_id if submitter_config else (submitter.model_name if submitter else "unknown")
        configured_submitter_provider = submitter_config.provider if submitter_config else ("openrouter" if submission.submitter_id == 11 else "lm_studio")
        actual_submitter_model = submitter_call.get("effective_model") or configured_submitter_model
        actual_submitter_provider = submitter_call.get("provider") or configured_submitter_provider
        actual_validator_model = validator_call.get("effective_model") or self.validator_model
        actual_validator_provider = validator_call.get("provider") or self.validator_provider
        creativity_emphasized = bool((submission.metadata or {}).get("creativity_emphasized"))
        
        # Broadcast
        await self._broadcast("submission_rejected", {
            "submission_id": submission.submission_id,
            "submitter_id": submission.submitter_id,
            "decision": "reject",
            "validator_feedback": result.reasoning,
            "validator_summary": result.summary,
            "creativity_emphasized": creativity_emphasized,
            "submitter_model": actual_submitter_model,
            "submitter_provider": actual_submitter_provider,
            "submitter_configured_model": configured_submitter_model,
            "submitter_configured_provider": configured_submitter_provider,
            "submitter_boosted": bool(submitter_call.get("boosted", False)),
            "submitter_boost_mode": submitter_call.get("boost_mode"),
            "reasoning": result.reasoning,
            "total_rejections": self.total_rejections,
            "validator_model": actual_validator_model,
            "validator_provider": actual_validator_provider,
            "validator_configured_model": self.validator_model,
            "validator_configured_provider": self.validator_provider,
            "validator_boosted": bool(validator_call.get("boosted", False)),
            "validator_boost_mode": validator_call.get("boost_mode"),
        })
        
        logger.info(f"Rejected submission from submitter {submission.submitter_id} (total: {self.total_rejections})")
        
        # Log key event to persistent log
        rejection_reason = result.summary[:200] if result.summary else result.reasoning[:200]
        creativity_prefix = "(Creativity Emphasized) " if creativity_emphasized else ""
        await self._add_persisted_event(
            "submission_rejected",
            f"{creativity_prefix}Submission from Submitter {submission.submitter_id} REJECTED WITH FEEDBACK: {rejection_reason}",
            {
                "submission_id": submission.submission_id,
                "submitter_id": submission.submitter_id,
                "total_rejections": self.total_rejections,
                "creativity_emphasized": creativity_emphasized,
            }
        )
        
        # Save stats
        await self._save_stats()

        await self._register_brainstorm_proof(submission, accepted=False)

    async def _cancel_validator_after_fatal_stop(self) -> None:
        """Cancel the validator loop when another task stops the run for a fatal error.

        A validator call still in flight would otherwise return after a later
        Start, pass the running check, and keep validating beside the new loop.
        """
        task = self._validator_task
        if task is None or task is asyncio.current_task() or task.done():
            return
        try:
            await _cancel_and_drain_task(task)
        except Exception as exc:
            logger.warning("Validator loop ended with an error while stopping: %s", exc)

    async def _handle_context_overflow(self, error: ContextAllocationError, *, role_id: str) -> None:
        """Stop the workflow when mandatory direct context cannot fit."""
        self.fatal_error_type = "context_overflow"
        self.fatal_error_message = str(error)
        self.is_running = False
        self._notify_top_level_terminal()

        logger.error("Fatal context overflow in %s: %s", role_id, error)

        current_task = asyncio.current_task()
        for submitter in self.submitters:
            try:
                if submitter._task is current_task:
                    submitter.is_running = False
                    submitter.state.is_active = False
                    continue
                await submitter.stop()
            except Exception as stop_exc:
                logger.warning(
                    "Failed to stop submitter %s after context overflow: %s",
                    submitter.submitter_id,
                    stop_exc,
                )

        await self._cancel_validator_after_fatal_stop()
        await queue_manager.clear()

        config_role_id = role_id
        if role_id == "aggregator_single_model":
            config_role_id = "aggregator_validator"
        role_config = api_client_manager.get_role_config(config_role_id)
        payload = {
            "workflow_mode": self._activity_workflow_mode(),
            "role_id": role_id,
            **context_overflow_model_payload(
                role_config,
                route=getattr(error, "route", None),
            ),
            "reason": CONTEXT_OVERFLOW_STOP_REASON,
            "message": CONTEXT_OVERFLOW_STOP_MESSAGE,
            "error_detail": str(error),
            **context_overflow_token_payload(error, config=role_config),
            "resolution": CONTEXT_OVERFLOW_RESOLUTION,
        }
        self.fatal_error_payload = dict(payload)
        await self._broadcast("context_overflow_error", payload)
        await self._add_persisted_event("context_overflow_error", payload["message"], payload)

    async def _handle_submitter_provider_repair_required(
        self,
        submitter: SubmitterAgent,
        error: ProviderRepairRequiredError,
    ) -> None:
        """Disable one redundant generation lane, or stop if none would remain.

        Main Submitter 1 is never a redundant lane: its model also serves the
        parent's own steps (topic, completion and title decisions, the solution
        path review), so its definitive failure stops the run for repair."""
        role_id = f"aggregator_submitter_{submitter.submitter_id}"
        if submitter.submitter_id == 1:
            await self._handle_provider_repair_required(error, role_id=role_id)
            return
        self.disabled_submitter_ids.add(submitter.submitter_id)
        submitter.is_running = False
        submitter.state.is_active = False
        remaining = [
            item for item in self.submitters
            if item.submitter_id not in self.disabled_submitter_ids
        ]
        if not remaining:
            await self._handle_provider_repair_required(error, role_id=role_id)
            return
        payload = {
            "workflow_mode": self._activity_workflow_mode(),
            "role_id": role_id,
            "submitter_id": submitter.submitter_id,
            "provider": error.provider,
            "provider_label": error.provider_label,
            "model": error.model,
            "reason": error.reason,
            "recoverable": True,
            "workflow_continues": True,
            "message": (
                f"Submitter {submitter.submitter_id} was disabled for this run after "
                f"{error.provider_label} reported a spending or entitlement limit. "
                f"Research continues with {len(remaining)} submitter lane(s)."
            ),
            "terminal_guidance": error.terminal_guidance,
        }
        payload = self._with_provider_route_identity(payload, error, role_id=role_id)
        await self._broadcast("provider_role_disabled", payload)
        await self._add_persisted_event(
            "provider_role_disabled",
            payload["message"],
            payload,
        )

    async def _handle_lean_workspace_repair_required(
        self,
        error: LeanWorkspaceRepairRequiredError,
    ) -> None:
        """Stop every lane: Lean cannot check the proof submissions they produce."""
        logger.error("Aggregator stopped because Lean 4 needs repair: %s", error)
        self.fatal_error_type = LEAN_WORKSPACE_REPAIR_REQUIRED_REASON
        self.fatal_error_message = str(error)
        self.is_running = False
        self._notify_top_level_terminal()
        current_task = asyncio.current_task()
        for submitter in self.submitters:
            if submitter._task is current_task:
                submitter.is_running = False
                submitter.state.is_active = False
                continue
            await submitter.stop()
        await self._cancel_validator_after_fatal_stop()
        await queue_manager.clear()
        payload = error.to_repair_event(
            workflow_mode=self._activity_workflow_mode(),
            stopped_subject="Aggregator",
        )
        self.fatal_error_payload = dict(payload)
        await self._broadcast(LEAN_WORKSPACE_REPAIR_REQUIRED_REASON, payload)
        await self._add_persisted_event(
            LEAN_WORKSPACE_REPAIR_REQUIRED_REASON,
            payload["message"],
            payload,
        )

    async def _handle_provider_repair_required(
        self,
        error: ProviderRepairRequiredError,
        *,
        role_id: str,
    ) -> None:
        """Stop when a definitive provider failure blocks workflow progression."""
        self.fatal_error_type = "provider_repair_required"
        self.fatal_error_message = str(error)
        self.is_running = False
        self._notify_top_level_terminal()
        current_task = asyncio.current_task()
        for submitter in self.submitters:
            if submitter._task is current_task:
                submitter.is_running = False
                submitter.state.is_active = False
                continue
            await submitter.stop()
        await self._cancel_validator_after_fatal_stop()
        await queue_manager.clear()
        label = provider_role_label(role_id) or role_id
        model_text = f" model '{error.model}' for" if error.model else ""
        reported = sanitize_provider_error_text(error.error_detail, max_chars=400)
        payload = {
            "workflow_mode": self._activity_workflow_mode(),
            # A parent workflow turns this payload into its stop event; the tag makes
            # that event raise the model-error popup and tells the 24/7 Director
            # the run needs the user's repair.
            "notification_kind": "model_error",
            "role_id": role_id,
            "provider": error.provider,
            "provider_label": error.provider_label,
            "model": error.model,
            "reason": error.reason,
            "recoverable": True,
            "workflow_continues": False,
            "fatal": True,
            "title": f"{label} model failed: repair required",
            "message": (
                f"Research stopped because {error.provider_label} cannot serve{model_text} "
                f"the {label} ({role_id}), a role the research cannot continue without."
                + (f" Provider reported: {reported}" if reported else "")
            ),
            "error_detail": str(error),
            "terminal_guidance": error.terminal_guidance,
        }
        payload = self._with_provider_route_identity(payload, error, role_id=role_id)
        self.fatal_error_payload = dict(payload)
        await self._broadcast("provider_repair_required", payload)
        await self._add_persisted_event(
            "provider_repair_required",
            payload["message"],
            payload,
        )

    def _with_provider_route_identity(
        self,
        payload: Dict[str, Any],
        error: ProviderRepairRequiredError,
        *,
        role_id: str,
    ) -> Dict[str, Any]:
        """Name the failing route in a provider-error payload and its persisted message."""
        fields = api_client_manager.route_identity_for_role(
            role_id,
            workflow_mode=str(payload.get("workflow_mode") or ""),
            error=error,
        )
        attributed = merge_route_identity(payload, fields)
        attributed["message"] = with_route_identity(attributed.get("message"), fields)
        return attributed
    
    async def _perform_cleanup_review(self) -> None:
        """
        Perform a cleanup review of the accepted submissions database.
        
        Called every 7 acceptances to check if any previously accepted submission
        should now be removed due to redundancy, contradictions, etc.
        """
        removal_proposal = None
        try:
            self.cleanup_reviews_performed += 1
            
            logger.info("=" * 80)
            logger.info("CLEANUP DEBUG: ================== COORDINATOR CLEANUP REVIEW START ==================")
            logger.info("=" * 80)
            logger.info(f"CLEANUP DEBUG: Review #{self.cleanup_reviews_performed}")
            logger.info(f"CLEANUP DEBUG: Triggered at total_acceptances={self.total_acceptances} (every 7 acceptances)")
            logger.info(f"CLEANUP DEBUG: Trigger condition check: {self.total_acceptances} % 7 == {self.total_acceptances % 7}")
            logger.info(f"CLEANUP DEBUG: Stats - removals_proposed={self.removals_proposed}, removals_executed={self.removals_executed}")
            
            logger.info(f"Starting cleanup review #{self.cleanup_reviews_performed} (triggered at {self.total_acceptances} acceptances)")
            
            await self._broadcast("cleanup_review_started", {
                "review_number": self.cleanup_reviews_performed,
                "total_acceptances": self.total_acceptances
            })
            
            # Phase 1: Ask validator to review for potential removal
            logger.info("CLEANUP DEBUG: >>> PHASE 1: Calling validator.perform_cleanup_review()...")
            removal_proposal = await self.validator.perform_cleanup_review()
            logger.info(f"CLEANUP DEBUG: <<< PHASE 1 Complete: removal_proposal={removal_proposal}")
            
            if removal_proposal is None:
                # No removal needed
                logger.info("CLEANUP DEBUG: No removal proposal returned (None) - cleanup review complete")
                logger.info(f"Cleanup review #{self.cleanup_reviews_performed}: No removal needed")
                await self._broadcast("cleanup_review_complete", {
                    "review_number": self.cleanup_reviews_performed,
                    "removal_proposed": False,
                    "removal_executed": False
                })
                logger.info("CLEANUP DEBUG: ================== COORDINATOR CLEANUP REVIEW END (No Removal) ==================")
                return
            
            # Removal proposed
            self.removals_proposed += 1
            submission_number = removal_proposal["submission_number"]
            removal_reasoning = removal_proposal["reasoning"]
            
            logger.info(f"CLEANUP DEBUG: REMOVAL PROPOSED for submission #{submission_number}")
            logger.info(f"CLEANUP DEBUG: Removal reasoning: {removal_reasoning[:300]}...")
            logger.info(
                f"Cleanup review #{self.cleanup_reviews_performed}: Removal proposed for submission #{submission_number}"
            )
            
            await self._broadcast("cleanup_removal_proposed", {
                "review_number": self.cleanup_reviews_performed,
                "submission_number": submission_number,
                "reasoning": removal_reasoning[:500]  # Truncate for broadcast
            })
            
            # Phase 2: Get the submission content for validation
            logger.info(f"CLEANUP DEBUG: >>> PHASE 2: Getting content for submission #{submission_number}...")
            submission_content = await shared_training_memory.get_submission_content(submission_number)
            
            if submission_content is None:
                logger.warning(f"CLEANUP DEBUG: SUBMISSION NOT FOUND - submission #{submission_number} does not exist in database")
                logger.warning(
                    f"Cleanup review #{self.cleanup_reviews_performed}: "
                    f"Submission #{submission_number} not found for validation"
                )
                await self._broadcast("cleanup_review_complete", {
                    "review_number": self.cleanup_reviews_performed,
                    "removal_proposed": True,
                    "removal_executed": False,
                    "reason": "Submission not found"
                })
                logger.info("CLEANUP DEBUG: ================== COORDINATOR CLEANUP REVIEW END (Not Found) ==================")
                return
            
            logger.info(f"CLEANUP DEBUG: <<< PHASE 2 Complete: Got submission content, length={len(submission_content)} chars")
            logger.debug(f"CLEANUP DEBUG: Submission content preview:\n{submission_content[:500]}...")
            
            # Phase 3: Validate the removal decision
            logger.info("CLEANUP DEBUG: >>> PHASE 3: Calling validator.validate_removal()...")
            removal_validated = await self.validator.validate_removal(
                submission_number=submission_number,
                submission_content=submission_content,
                removal_reasoning=removal_reasoning
            )
            logger.info(f"CLEANUP DEBUG: <<< PHASE 3 Complete: removal_validated={removal_validated}")
            
            if not removal_validated:
                logger.info(f"CLEANUP DEBUG: REMOVAL NOT VALIDATED - keeping submission #{submission_number}")
                logger.info(
                    f"Cleanup review #{self.cleanup_reviews_performed}: "
                    f"Removal of submission #{submission_number} was NOT validated"
                )
                await self._broadcast("cleanup_review_complete", {
                    "review_number": self.cleanup_reviews_performed,
                    "removal_proposed": True,
                    "removal_executed": False,
                    "reason": "Removal not validated"
                })
                logger.info("CLEANUP DEBUG: ================== COORDINATOR CLEANUP REVIEW END (Not Validated) ==================")
                return
            
            # Phase 4: Execute the removal
            logger.info(f"CLEANUP DEBUG: >>> PHASE 4: Executing removal of submission #{submission_number}...")
            removal_success = await shared_training_memory.remove_submission(submission_number, trigger_rechunk=False)
            logger.info(f"CLEANUP DEBUG: <<< PHASE 4 Complete: removal_success={removal_success}")
            
            if removal_success:
                self.removals_executed += 1
                logger.info(f"CLEANUP DEBUG: REMOVAL EXECUTED SUCCESSFULLY for submission #{submission_number}")
                logger.info(f"CLEANUP DEBUG: Total removals executed: {self.removals_executed}")
                logger.info(
                    f"Cleanup review #{self.cleanup_reviews_performed}: "
                    f"Successfully removed submission #{submission_number}"
                )
                await self._broadcast("cleanup_submission_removed", {
                    "review_number": self.cleanup_reviews_performed,
                    "submission_number": submission_number,
                    "reasoning": removal_reasoning[:500],
                    "total_removals": self.removals_executed
                })
                
                # Full RAG rebuild so deleted content is no longer retrievable
                await self._rebuild_shared_training_rag_after_cleanup()
                
                # Log key event to persistent log
                await self._add_persisted_event(
                    "cleanup_submission_removed",
                    f"Cleanup removed submission #{submission_number}: {removal_reasoning[:200]}",
                    {"submission_number": submission_number, "total_removals": self.removals_executed}
                )
                
                # Save stats
                await self._save_stats()
            else:
                logger.warning(f"CLEANUP DEBUG: REMOVAL FAILED for submission #{submission_number}")
                logger.warning(
                    f"Cleanup review #{self.cleanup_reviews_performed}: "
                    f"Failed to remove submission #{submission_number}"
                )
            
            await self._broadcast("cleanup_review_complete", {
                "review_number": self.cleanup_reviews_performed,
                "removal_proposed": True,
                "removal_executed": removal_success,
                "submission_number": submission_number
            })
            
            logger.info(f"CLEANUP DEBUG: ================== COORDINATOR CLEANUP REVIEW END (Success={removal_success}) ==================")
            
        except ModelOutputContractError as e:
            # Not a "no removal" decision: the reply stayed unusable after one repair.
            from backend.autonomous.agents.output_contract import report_model_output_contract_failure

            await report_model_output_contract_failure(
                self.validator.role_id,
                e,
                model=self.validator.model_name,
                outcome="This cleanup review was skipped and every submission was kept.",
            )
            await self._broadcast("cleanup_review_complete", {
                "review_number": self.cleanup_reviews_performed,
                "removal_proposed": removal_proposal is not None,
                "removal_executed": False,
                "reason": "Validator reply could not be used"
            })
        except Exception as e:
            logger.error(f"CLEANUP DEBUG: EXCEPTION in _perform_cleanup_review: {e}", exc_info=True)
            logger.error(f"Cleanup review failed: {e}", exc_info=True)
            await self._broadcast("cleanup_review_error", {
                "review_number": self.cleanup_reviews_performed,
                "error": "Cleanup review encountered an internal error"
            })
    
    async def _on_training_update(self) -> None:
        """Callback when shared training is updated - trigger NON-BLOCKING re-chunking."""
        if self._rechunk_task and not self._rechunk_task.done():
            self._rechunk_follow_up_requested = True
            logger.info("Coalesced training update behind the active RAG commit")
            return
        
        # Launch re-chunking in background task
        self._rechunk_task = asyncio.create_task(self._rechunk_training_data())
        logger.info("Launched background re-chunking task (validator continues processing)")

    def _brainstorm_context_source_id(self) -> str:
        """Return the source ID used by linked inline brainstorm ProofRecords."""
        return self._brainstorm_proof_source_id()

    async def get_projected_shared_training_content(self, *, formatted: bool = False) -> str:
        """Return the same run-scoped accepted-memory projection for every caller."""
        return await shared_training_memory.get_model_context_content(
            proof_database=self.proof_database_store,
            requesting_run_id=self.proof_context_requesting_run_id,
            source_id=self._brainstorm_context_source_id(),
            formatted=formatted,
        )

    async def refresh_live_context_projection(
        self,
        *,
        source_id: str,
        requesting_run_id: str,
    ) -> bool:
        """Rebuild active shared-training RAG after a proof prune or restore."""
        if (
            not self.is_running
            or source_id != self._brainstorm_context_source_id()
            or requesting_run_id != self.proof_context_requesting_run_id
        ):
            return False
        await self._rebuild_shared_training_rag_after_cleanup()
        return True
    
    async def _rechunk_training_data(self) -> None:
        """Background task that rebuilds shared-training RAG after an acceptance."""
        try:
            await self._rebuild_shared_training_rag_after_cleanup()
        except asyncio.CancelledError:
            logger.info("Shared-training re-chunking cancelled")
            raise  # Re-raise to properly clean up task
        except Exception as e:
            logger.error(f"Shared-training re-chunking FAILED: {e}", exc_info=True)
            await self._broadcast("rechunk_error", {
                "error": "Incremental re-chunking failed",
                "message": "Incremental re-chunking failed but system continues"
            })
        finally:
            if self._rechunk_follow_up_requested and self.is_running:
                self._rechunk_follow_up_requested = False
                self._rechunk_task = asyncio.create_task(self._rechunk_training_data())
    
    async def _rebuild_shared_training_rag_after_cleanup(self) -> None:
        """Full RAG rebuild of shared-training content.

        Used after every acceptance, cleanup removal, and proof prune/restore:
        drop all shared-training RAG sources and re-add the current file's
        live-context projection so retrieval stays consistent with the database.
        """
        current_path = Path(shared_training_memory.file_path)
        current_count = await shared_training_memory.get_insights_count()
        
        async with rag_operation_lock.operation("Aggregator cleanup full re-rag"):
            # Collect every source name that could contain shared-training chunks
            candidate_sources = [current_path.name, current_path.with_suffix(".tmp").name]
            for size in rag_config.submitter_chunk_intervals:
                candidate_sources.append(f"rag_shared_training_update_{size}")
            
            for source in dict.fromkeys(candidate_sources):
                await rag_manager.remove_document(source)
            
            if current_count > 0 and current_path.exists():
                projected_content = await self.get_projected_shared_training_content(
                    formatted=True
                )
                await rag_manager.add_text(
                    projected_content,
                    current_path.name,
                    chunk_sizes=rag_config.submitter_chunk_intervals,
                    is_permanent=False,
                )
            
            await shared_training_memory.mark_submissions_ragged(current_count)
            logger.info(f"Cleanup full re-RAG complete: {current_count} live submissions re-indexed")
    
    async def get_status(self) -> SystemStatus:
        """Get current system status."""
        queue_size = await queue_manager.size()
        shared_training_size = await shared_training_memory.get_insights_count()
        
        acceptance_rate = 0.0
        if self.total_submissions > 0:
            acceptance_rate = self.total_acceptances / self.total_submissions
        
        return SystemStatus(
            is_running=self.is_running,
            queue_size=queue_size,
            total_submissions=self.total_submissions,
            total_acceptances=self.total_acceptances,
            total_rejections=self.total_rejections,
            acceptance_rate=acceptance_rate,
            submitter_states=[s.get_state() for s in self.submitters],
            shared_training_size=shared_training_size,
            cleanup_reviews_performed=self.cleanup_reviews_performed,
            removals_proposed=self.removals_proposed,
            removals_executed=self.removals_executed,
            fatal_error_type=self.fatal_error_type,
            fatal_error_message=self.fatal_error_message,
        )
    
    async def get_results(self) -> str:
        """Get all accepted submissions (plain content for API/display)."""
        return await shared_training_memory.get_all_content()
    
    async def get_results_formatted(self) -> str:
        """Get all accepted submissions with formatting for file export."""
        return await shared_training_memory.get_all_content_formatted()
    
    async def get_model_settings(self) -> Dict[str, Any]:
        """Get current aggregator model settings."""
        submitter_info = []
        for submitter in self.submitters:
            submitter_info.append({
                "submitter_id": submitter.submitter_id,
                "model_id": submitter.model_name,
                "context_window": getattr(submitter, 'context_window', rag_config.submitter_context_window),
                "max_output_tokens": getattr(submitter, 'max_output_tokens', rag_config.submitter_max_output_tokens)
            })
        
        settings = {
            "submitter_configs": submitter_info,
            "validator_model": self.validator.model_name if self.validator else "",
            "num_submitters": len(self.submitters)
        }
        return settings
    
    async def clear_all_submissions(self) -> None:
        """Clear all accepted submissions and reset the system."""
        logger.info("Clearing all accepted submissions and resetting system...")
        
        # Stop system if running
        was_running = self.is_running
        if was_running:
            await self.stop()
        
        # Clear shared training memory
        async with shared_training_memory._lock:
            shared_training_memory.insights.clear()
            shared_training_memory.proof_appendix = ""
            shared_training_memory.submission_count = 0
            shared_training_memory.last_ragged_submission_count = 0
            await shared_training_memory._save()
        
        # Clear local rejection logs for all submitters
        for submitter in self.submitters:
            await submitter.local_memory.clear()
        await LocalTrainingMemory.clear_default_logs()
        
        # Clear RAG database
        try:
            await rag_manager.clear_all_documents_async()
            logger.info("Cleared RAG database")
        except Exception as e:
            logger.error(f"Failed to clear RAG database: {e}")
        
        # Reset coordinator stats
        self.total_submissions = 0
        self.total_acceptances = 0
        self.total_rejections = 0
        self.cleanup_reviews_performed = 0
        self.removals_proposed = 0
        self.removals_executed = 0
        
        # Clear persisted stats
        await self._save_stats()
        
        # Clear event log
        await event_log.clear()
        
        # Clear queue
        await queue_manager.clear()
        
        logger.info("All submissions cleared and system reset")
        await self._broadcast("system_reset", {"message": "All submissions cleared"})
        await self._add_persisted_event(
            "system_reset",
            "All submissions cleared",
            {},
        )
    
    def set_websocket_broadcaster(self, broadcaster: Callable) -> None:
        """Set WebSocket broadcaster function."""
        self.websocket_broadcaster = broadcaster

    def _activity_workflow_mode(self) -> str:
        """Top-level manual runs own aggregator activity; child runs report to Autonomous."""
        return "aggregator" if self.persist_event_log else "autonomous"

    async def _add_persisted_event(
        self,
        event_type: str,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist only top-level manual Aggregator activity."""
        if self.persist_event_log:
            await event_log.add_event(event_type, message, metadata or {})
    
    async def _broadcast(self, event_type: str, data: Dict) -> None:
        """Broadcast event via WebSocket."""
        if self.websocket_broadcaster:
            try:
                await self.websocket_broadcaster(event_type, data)
            except Exception as e:
                logger.error(f"Broadcast failed: {e}")


# Global coordinator instance
coordinator = Coordinator()

