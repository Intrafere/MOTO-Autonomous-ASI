"""
Submitter agent - generates submissions in parallel with other submitters.
Cycles through chunk sizes (256 → 512 → 768 → 1024) independently.
"""
import asyncio
import contextlib
from typing import Any, Optional, Dict, Callable, Sequence
import logging
import httpx
import uuid

from backend.shared.config import rag_config, system_config
from backend.shared.models import Submission, SubmitterState
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.wolfram_tool import wolfram_use_for_brainstorm
from backend.shared.brainstorm_proof_gate import is_lean_proof_submission, verify_brainstorm_proof_candidate
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.free_model_manager import free_model_manager
from backend.shared.json_parser import parse_json, sanitize_model_output_for_retry_context
from backend.shared.response_extraction import extract_message_text
from backend.aggregator.core.context_allocator import ContextAllocationError, context_allocator
from backend.shared.lean4_client import LeanWorkspaceRepairRequiredError
from backend.shared.prompt_feedback_budget import shed_oldest_feedback
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRepairRequiredError,
)
from backend.shared.provider_route_identity import merge_route_identity, route_identity_from_error
from backend.aggregator.core.queue_manager import queue_manager
from backend.aggregator.memory.shared_training import shared_training_memory
from backend.aggregator.memory.local_training import LocalTrainingMemory
from backend.aggregator.prompts.submitter_prompts import (
    CREATIVITY_EMPHASIS_BOOST_PROMPT,
    build_submitter_prompt,
    get_submitter_json_schema,
)

logger = logging.getLogger(__name__)


def _requires_lean_retry_schema(llm_output: str, lean4_enabled: bool) -> bool:
    """Keep malformed Lean candidate retries on the proof-gated response variant."""
    return bool(
        lean4_enabled
        and (
            '"lean_proof"' in llm_output
            or '"lean_code"' in llm_output
            or '"theorem_statement"' in llm_output
        )
    )


def free_model_exhaustion_route_identity(
    role_id: str,
    *,
    error: Optional[BaseException] = None,
    display_role_id: str = "",
    workflow_mode: str = "",
) -> Dict[str, str]:
    """Route identity for a wait after a role's free OpenRouter options ran out.

    A route carried by ``error`` names the leg that failed last. Without one,
    the error came from the role's primary route (its configured model and
    pinned host) when no free-model rotation leg can have run: the account-credit
    short-circuit, or free-model looping and the auto-selector both disabled.
    Otherwise rotation ran, which calls OpenRouter with auto host routing.
    """
    display_role = display_role_id or role_id
    if error is not None and route_identity_from_error(error).get("route_kind"):
        return api_client_manager.route_identity_for_role(
            display_role,
            workflow_mode=workflow_mode,
            model_role_id=role_id,
            error=error,
        )
    account_credits_exhausted = "account free credits exhausted" in str(error or "").lower()
    if account_credits_exhausted or not (
        free_model_manager.looping_enabled or free_model_manager.auto_selector_enabled
    ):
        return api_client_manager.route_identity_for_role(
            display_role,
            workflow_mode=workflow_mode,
            provider="openrouter",
            route_kind="primary",
            model_role_id=role_id,
            error=error,
        )
    config = api_client_manager.get_role_config(role_id)
    model = ""
    if config is not None:
        model = str(
            (config.openrouter_model_id if config.provider == "openrouter" else "")
            or config.model_id
            or ""
        )
    return api_client_manager.route_identity_for_role(
        display_role,
        workflow_mode=workflow_mode,
        error=error,
        model=model,
        provider="openrouter",
        route_kind="free_rotation",
        model_role_id=role_id,
        configured_host_provider="",
    )


class SubmitterAgent:
    """
    Submitter agent that generates submissions.
    Runs in parallel with other submitters.
    Each submitter can use its own model and context window configuration.
    """

    @property
    def user_prompt(self) -> str:
        """Build the current model-visible prompt from canonical proof state."""
        if self._proof_database_store is None:
            return self._base_user_prompt
        return self._proof_database_store.inject_into_prompt(
            self._base_user_prompt,
            requesting_run_id=self._proof_context_requesting_run_id,
        )
    
    def __init__(
        self,
        submitter_id: int,
        model_name: str,
        user_prompt: str,
        user_files_content: Dict[str, str],
        websocket_broadcaster: Optional[Callable] = None,
        context_window: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        coordinator: Optional[Any] = None,
        creativity_emphasis_boost_enabled: bool = False,
        proof_database_store: Optional[Any] = None,
        local_rejection_log_dir: Optional[Any] = None,
        local_rejection_log_template: Optional[str] = None,
        reset_local_rejection_log_on_initialize: bool = False,
        assistant_workflow_mode_override: Optional[str] = None,
        solution_path_manager: Optional[Any] = None,
        proof_context_requesting_run_id: str = "",
        enable_wolfram_tool: bool = True,
    ):
        self.submitter_id = submitter_id
        self.enable_wolfram_tool = enable_wolfram_tool
        self.model_name = model_name
        self._base_user_prompt = user_prompt
        self._proof_database_store = proof_database_store
        self._proof_context_requesting_run_id = proof_context_requesting_run_id
        self.user_files_content = user_files_content
        self.websocket_broadcaster = websocket_broadcaster
        self.coordinator = coordinator
        self.creativity_emphasis_boost_enabled = creativity_emphasis_boost_enabled
        self.assistant_workflow_mode_override = assistant_workflow_mode_override
        self.solution_path_manager = solution_path_manager
        
        # Per-submitter context settings (fall back to global config if not provided)
        self.context_window = context_window if context_window is not None else rag_config.submitter_context_window
        self.max_output_tokens = max_output_tokens if max_output_tokens is not None else rag_config.submitter_max_output_tokens
        
        # State
        self.state = SubmitterState(submitter_id=submitter_id)
        self.chunk_sizes = rag_config.submitter_chunk_intervals
        self.current_chunk_index = 0
        
        # Memory
        self.local_memory = LocalTrainingMemory(
            submitter_id,
            base_dir=local_rejection_log_dir,
            file_name_template=local_rejection_log_template,
            reset_on_initialize=reset_local_rejection_log_on_initialize,
        )
        
        # Control
        self.is_running = False
        self._task: Optional[asyncio.Task] = None
        self.submission_callback: Optional[callable] = None
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = f"aggregator_submitter_{submitter_id}"
        self.task_tracking_callback: Optional[Callable] = None
    
    async def initialize(self) -> None:
        """Initialize submitter agent."""
        await self.local_memory.initialize()
        logger.info(f"Submitter {self.submitter_id} initialized with model {self.model_name}")
    
    def set_submission_callback(self, callback: callable) -> None:
        """Set callback for when submissions are generated."""
        self.submission_callback = callback
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"agg_sub{self.submitter_id}_{self.task_sequence:03d}"

    def _generation_temperature_variant(self) -> int:
        """Spread copy of this submitter among submitters running the same model (0 for the first)."""
        if self.coordinator and hasattr(self.coordinator, "submitter_temperature_variant"):
            return self.coordinator.submitter_temperature_variant(self.submitter_id)
        return 0

    def _should_use_creativity_emphasis(self) -> bool:
        """Enable the special prompt on every fifth valid submission slot."""
        return (
            self.creativity_emphasis_boost_enabled
            and (self.state.total_submissions + 1) % 5 == 0
        )
    
    async def start(self) -> None:
        """Start the submitter agent."""
        self.is_running = True
        self.state.is_active = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(f"Submitter {self.submitter_id} started")
    
    async def stop(self) -> None:
        """Stop the submitter agent."""
        self.is_running = False
        self.state.is_active = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        logger.info(f"Submitter {self.submitter_id} stopped")
    
    async def _run_loop(self) -> None:
        """Main run loop - continuously generate submissions."""
        iteration = 0
        logger.info(f"Submitter {self.submitter_id} run loop started - will run continuously until stopped")
        
        while self.is_running:
            try:
                # Check if we should pause due to queue overflow or per-submitter fairness cap
                if self.coordinator and await self.coordinator.should_pause_submitter(self.submitter_id):
                    logger.debug(f"Submitter {self.submitter_id} paused (queue overflow or per-submitter cap)")
                    await asyncio.sleep(2)  # Wait before checking again
                    continue
                
                iteration += 1
                logger.debug(f"Submitter {self.submitter_id} iteration {iteration} - generating submission...")
                
                submission = await self._generate_submission()
                if submission:
                    # Hold submission until queue has capacity (prevents overflow when
                    # the LLM call was already in-flight when the queue filled up).
                    # Also respect the per-submitter fairness cap so a fast submitter
                    # that just finished a call doesn't push itself over its personal limit.
                    while self.is_running:
                        if self.coordinator:
                            if not await self.coordinator.should_pause_submitter(self.submitter_id):
                                break
                            queue_size = await queue_manager.size()
                            logger.debug(
                                f"Submitter {self.submitter_id}: Holding submission "
                                f"(queue={queue_size}, own>{system_config.per_submitter_queue_threshold} possible)"
                            )
                        else:
                            queue_size = await queue_manager.size()
                            if queue_size < system_config.queue_overflow_threshold:
                                break
                            logger.debug(f"Submitter {self.submitter_id}: Queue full ({queue_size}), holding submission")
                        await asyncio.sleep(2)

                    if self.submission_callback and self.is_running:
                        await self.submission_callback(submission)
                        logger.info(f"Submitter {self.submitter_id} generated submission {submission.submission_id} (iteration {iteration})")
                else:
                    logger.warning(f"Submitter {self.submitter_id} iteration {iteration} - submission generation returned None (will retry)")
                
                # Brief delay between submissions
                await asyncio.sleep(2)
                
            except FreeModelExhaustedError as e:
                # All free models exhausted after retries - wait briefly and retry
                logger.warning(f"Submitter {self.submitter_id}: all free models exhausted: {e}")
                await api_client_manager.emit_and_wait_for_retry(
                    merge_route_identity(
                        {
                            "provider": "openrouter",
                            "provider_label": "OpenRouter free models",
                            "role_id": self.role_id,
                            "retry_after_seconds": 120,
                            "reason": "free_models_exhausted",
                        },
                        free_model_exhaustion_route_identity(self.role_id, error=e),
                    ),
                    role_id=self.role_id,
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
            except RetryableProviderError as e:
                logger.warning(
                    "Submitter %s paused for retryable provider failure: %s",
                    self.submitter_id,
                    e,
                )
                await api_client_manager.wait_for_retryable_provider_error(
                    e,
                    role_id=self.role_id,
                    should_stop=lambda: not self.is_running,
                )
            except ProviderRepairRequiredError as e:
                if self.coordinator and hasattr(
                    self.coordinator,
                    "_handle_submitter_provider_repair_required",
                ):
                    await self.coordinator._handle_submitter_provider_repair_required(
                        self,
                        e,
                    )
                else:
                    self.is_running = False
                    self.state.is_active = False
                break
            except LeanWorkspaceRepairRequiredError as e:
                # Lean is shared by every lane, so the whole Aggregator stops.
                if self.coordinator and hasattr(
                    self.coordinator,
                    "_handle_lean_workspace_repair_required",
                ):
                    await self.coordinator._handle_lean_workspace_repair_required(e)
                else:
                    self.is_running = False
                    self.state.is_active = False
                break
            except ContextAllocationError as e:
                logger.error("Submitter %s context overflow: %s", self.submitter_id, e)
                if self.coordinator and hasattr(self.coordinator, "_handle_context_overflow"):
                    await self.coordinator._handle_context_overflow(e, role_id=self.role_id)
                else:
                    self.is_running = False
                    self.state.is_active = False
                break
            except Exception as e:
                logger.error(f"Submitter {self.submitter_id} error on iteration {iteration}: {e}", exc_info=True)
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "unknown",
                        "provider_label": f"Aggregator submitter {self.submitter_id}",
                        "role_id": self.role_id,
                        "retry_attempt": iteration,
                        "retry_after_seconds": 5,
                        "reason": "submitter_loop_retry",
                        "error_summary": str(e),
                    },
                    role_id=self.role_id,
                    should_stop=lambda: not self.is_running,
                    error=e,
                )
        
        logger.warning(f"Submitter {self.submitter_id} run loop EXITED after {iteration} iterations - is_running={self.is_running}")
    
    @staticmethod
    def _render_completion_reviews(reviews: Sequence[str]) -> str:
        """Render whole completion-review entries, oldest first."""
        if not reviews:
            return ""
        entries = "\n\n".join(
            f"Review {index}:\n{review}" for index, review in enumerate(reviews, 1)
        )
        return (
            "Reviews of this brainstorm (oldest first) decided that more work is needed:\n\n"
            f"{entries}"
        )

    async def _generate_submission(self) -> Optional[Submission]:
        """Generate a single submission."""
        try:
            creativity_emphasized = self._should_use_creativity_emphasis()
            # Get current chunk size
            chunk_size = self.chunk_sizes[self.current_chunk_index]
            
            # Cycle to next chunk size for next iteration
            self.current_chunk_index = (self.current_chunk_index + 1) % len(self.chunk_sizes)
            
            # Get context
            shared_training_content = (
                await self.coordinator.get_projected_shared_training_content()
                if self.coordinator
                else await shared_training_memory.get_all_content()
            )
            local_training_content = ""  # Local training would be added if implemented
            from backend.shared.utils import count_tokens
            max_allowed_tokens = rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)
            from backend.shared.solution_path.integration import with_budgeted_solver_plan
            rejection_entries = await self.local_memory.get_rejection_entries()
            visible_rejections = tuple(rejection_entries[-5:])
            visible_reviews = (
                (await self.coordinator.get_completion_review_guidance())[-5:]
                if self.coordinator
                else ()
            )

            def shed_oldest_entry() -> bool:
                """Drop the oldest review, then the oldest rejection; keep each newest."""
                nonlocal visible_reviews, visible_rejections
                shed = shed_oldest_feedback((visible_reviews, visible_rejections))
                if shed is None:
                    return False
                visible_reviews, visible_rejections = shed
                return True

            async def assemble_prompt(selected_rejections, use_creativity):
                rejection_text = (
                    self.local_memory.render_rejections(selected_rejections)
                    if selected_rejections
                    else ""
                )
                allocation_result = await context_allocator.allocate_submitter_context(
                    user_prompt=self.user_prompt,
                    json_schema=self._get_json_schema(),
                    system_prompt=(
                        f"{self._get_system_prompt()}\n\n{CREATIVITY_EMPHASIS_BOOST_PROMPT}"
                        if use_creativity
                        else self._get_system_prompt()
                    ),
                    shared_training_content=shared_training_content,
                    local_training_content=local_training_content,
                    rejection_log_content=rejection_text,
                    user_files_content=self.user_files_content,
                    chunk_size=chunk_size,
                    context_window=self.context_window,
                    max_output_tokens=self.max_output_tokens,
                    completion_review_content=self._render_completion_reviews(visible_reviews),
                )
                rag_evidence = ""
                if allocation_result["rag_context"]:
                    rag_evidence = allocation_result["rag_context"].text
                assembled = build_submitter_prompt(
                    self.user_prompt,
                    allocation_result["direct"],
                    rag_evidence,
                    creativity_emphasized=use_creativity,
                    lean4_enabled=system_config.lean4_enabled,
                )
                assembled = with_budgeted_solver_plan(
                    assembled, self.solution_path_manager, max_allowed_tokens
                )
                return allocation_result, assembled, count_tokens(assembled)

            while True:
                try:
                    allocation, prompt, actual_prompt_tokens = await assemble_prompt(
                        visible_rejections,
                        creativity_emphasized,
                    )
                except ContextAllocationError as exc:
                    actual_prompt_tokens = exc.required_tokens or max_allowed_tokens + 1
                    if creativity_emphasized:
                        creativity_emphasized = False
                        continue
                    if shed_oldest_entry():
                        continue
                    raise

                if actual_prompt_tokens <= max_allowed_tokens:
                    break
                if creativity_emphasized:
                    logger.warning(
                        "Submitter %s skipped creativity emphasis because assembled prompt exceeded context budget "
                        "(%s > %s tokens). Retrying this turn with the normal submitter prompt.",
                        self.submitter_id,
                        actual_prompt_tokens,
                        max_allowed_tokens,
                    )
                    creativity_emphasized = False
                    continue
                if shed_oldest_entry():
                    continue
                raise ContextAllocationError(
                    f"Submitter {self.submitter_id} context overflow: mandatory direct context requires "
                    f"{actual_prompt_tokens:,} tokens, but the submitter can only accept {max_allowed_tokens:,} "
                    f"input tokens (context window: {self.context_window:,}, output reserve: {self.max_output_tokens:,}). "
                    "This prompt must be direct-injected. Please condense into a new prompt and restart, "
                    "or select a submitter model with a larger context window.",
                    required_tokens=actual_prompt_tokens,
                    available_tokens=max_allowed_tokens,
                    context_window=self.context_window,
                    output_reserve=self.max_output_tokens,
                )

            task_id = self.get_current_task_id()
            await api_client_manager.prewarm_assistant_memory_context(
                task_id=task_id,
                role_id=self.role_id,
                prompt=prompt,
                workflow_mode_override=self.assistant_workflow_mode_override,
            )

            logger.debug(f"Submitter {self.submitter_id} prompt: {actual_prompt_tokens} tokens (max: {max_allowed_tokens})")
            
            # Log RAG usage for transparency
            if allocation.get("rag_context") and allocation["rag_context"].text:
                logger.info(
                    f"Submitter {self.submitter_id} using RAG context: {len(allocation['rag_context'].evidence)} evidence chunks, "
                    f"{allocation['rag_context'].metadata.get('token_count', 0)} tokens, "
                    f"coverage={allocation['rag_context'].coverage:.2f}"
                )
            else:
                logger.debug(f"Submitter {self.submitter_id}: All content direct-injected, no RAG context used")
            
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Generate completion with retry for 400 errors
            response = None
            call_metadata = {}
            max_retries = max(3, len(visible_rejections) + len(visible_reviews) + 1)
            
            for attempt in range(max_retries):
                try:
                    # Use api_client_manager for boost support
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature_variant=self._generation_temperature_variant(),
                        max_tokens=self.max_output_tokens,  # Per-submitter max output tokens
                        _moto_assistant_workflow_mode=self.assistant_workflow_mode_override,
                        _moto_context_shed_pending=(
                            creativity_emphasized
                            or len(visible_rejections) > 1
                            or len(visible_reviews) > 1
                        ),
                        _moto_wolfram_use=(
                            wolfram_use_for_brainstorm() if self.enable_wolfram_tool else ""
                        ),
                    )
                    call_metadata = api_client_manager.extract_call_metadata(response)
                    break  # Success
                    
                except ProviderContextLengthError as e:
                    # Skip the optional creativity block before shedding any
                    # feedback; then shed oldest feedback first, keeping the newest.
                    if creativity_emphasized or shed_oldest_entry():
                        creativity_emphasized = False
                        allocation, prompt, actual_prompt_tokens = await assemble_prompt(
                            visible_rejections,
                            False,
                        )
                        continue
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    raise ContextAllocationError.from_provider_error(
                        e,
                        f"Submitter {self.submitter_id} context overflow or provider context mismatch: "
                        f"the assembled prompt requires {actual_prompt_tokens:,} tokens and the configured "
                        f"input budget is {max_allowed_tokens:,} tokens (context window: {self.context_window:,}, "
                        f"output reserve: {self.max_output_tokens:,}). The provider rejected the request "
                        "as too large, so the loaded/provider context is smaller than configured. Please condense "
                        "into a new prompt and restart, select a larger-context model, or reload the local model "
                        "with the configured context window.",
                        required_tokens=actual_prompt_tokens,
                        available_tokens=max_allowed_tokens,
                        context_window=self.context_window,
                        output_reserve=self.max_output_tokens,
                    ) from e
                except (httpx.HTTPStatusError, ValueError) as e:
                    error_msg = str(e)
                    is_400_or_context = "400" in error_msg or "context" in error_msg.lower()

                    if "context" in error_msg.lower():
                        if self.task_tracking_callback:
                            self.task_tracking_callback("completed", task_id)
                        raise ContextAllocationError(
                            f"Submitter {self.submitter_id} context overflow or provider context mismatch: "
                            f"the assembled prompt requires {actual_prompt_tokens:,} tokens and the configured "
                            f"input budget is {max_allowed_tokens:,} tokens (context window: {self.context_window:,}, "
                            f"output reserve: {self.max_output_tokens:,}). The provider rejected the request "
                            "as too large, so the loaded/provider context is smaller than configured. Please condense "
                            "into a new prompt and restart, select a larger-context model, or reload the local model "
                            "with the configured context window.",
                            required_tokens=actual_prompt_tokens,
                            available_tokens=max_allowed_tokens,
                            context_window=self.context_window,
                            output_reserve=self.max_output_tokens,
                        ) from e
                    
                    if is_400_or_context and attempt < max_retries - 1:
                        backoff_time = min(2 ** attempt, 16)
                        logger.warning(
                            f"Submitter {self.submitter_id}: HTTP error (attempt {attempt + 1}/{max_retries}): {error_msg}. "
                            f"Retrying in {backoff_time}s..."
                        )
                        await api_client_manager.emit_and_wait_for_retry(
                            {
                                "provider": "configured_role",
                                "provider_label": "Configured provider",
                                "role_id": self.role_id,
                                "retry_attempt": attempt + 1,
                                "max_attempts": max_retries,
                                "retry_after_seconds": backoff_time,
                                "reason": "http_or_context_retry",
                                "error_summary": error_msg,
                            },
                            role_id=self.role_id,
                            should_stop=lambda: not self.is_running,
                            error=e,
                        )
                        continue
                    else:
                        # Final retry or non-recoverable error
                        logger.error(
                            f"Submitter {self.submitter_id}: Failed to generate completion after {attempt + 1} attempts: {e}"
                        )
                        # Notify task completed (failed but still completed)
                        if self.task_tracking_callback:
                            self.task_tracking_callback("completed", task_id)
                        return None  # Return None instead of crashing
                        
                except FreeModelExhaustedError:
                    raise
                except RetryableProviderError:
                    raise
                except ProviderRepairRequiredError:
                    raise
                except RuntimeError as e:
                    if "credits exhausted" in str(e).lower():
                        raise FreeModelExhaustedError(str(e))
                    logger.error(f"Submitter {self.submitter_id}: Unexpected error during completion: {e}")
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return None
                except Exception as e:
                    logger.error(f"Submitter {self.submitter_id}: Unexpected error during completion: {e}")
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return None
            
            # Extract content
            if not response or not response.get("choices"):
                logger.error(f"Submitter {self.submitter_id}: No choices in response")
                return None
            
            # Extract content from either 'content' or 'reasoning' field
            # Some reasoning models (e.g., DeepSeek R1, certain GPT variants) output JSON in 'reasoning' field
            message = response["choices"][0]["message"]
            llm_output = extract_message_text(message)
            
            # Cache model config on first successful API call (only relevant for LM Studio)
            try:
                await lm_studio_client.cache_model_load_config(self.model_name, {
                    "context_length": self.context_window,
                    "model_path": self.model_name
                })
            except Exception as exc:
                # Only applies to LM Studio models; cache misses should not fail a submission.
                logger.debug("Submitter %s skipped LM Studio cache warmup: %s", self.submitter_id, exc)
            
            # Parse JSON
            try:
                parsed = parse_json(llm_output)
                valid = True
            except Exception as parse_error:
                # Not corrupted, just invalid JSON - continue with conversational retry
                valid = False
                parsed = None
                error = str(parse_error)
            if not valid:
                # Two-stage conversational retry before final rejection
                logger.info(f"Submitter {self.submitter_id}: Initial JSON parse failed, attempting conversational retry")
                logger.debug(f"Parse error: {error}")

                lean_retry_required = _requires_lean_retry_schema(
                    llm_output,
                    system_config.lean4_enabled,
                )
                retry_schema = get_submitter_json_schema(
                    lean4_enabled=system_config.lean4_enabled
                )
                retry_variant_instruction = (
                    "Your failed response is recognizable as a Lean proof candidate. "
                    "You MUST preserve submission_type=\"lean_proof\" and every required "
                    "Lean proof field from the schema below; do not convert it into an ordinary idea.\n\n"
                    if lean_retry_required
                    else
                    "Return one complete allowed response variant from the schema below. "
                    "Do not drop its submission_type or required fields.\n\n"
                )
                
                # Stage 1: Guide proper JSON escaping for LaTeX
                retry_prompt_1 = (
                    "Your previous response could not be parsed as valid JSON.\n\n"
                    f"PARSE ERROR: {error}\n\n"
                    "JSON ESCAPING RULES FOR LaTeX:\n"
                    "LaTeX notation IS ALLOWED - but you must escape it properly in JSON:\n"
                    "1. Every backslash in your content needs ONE escape in JSON\n"
                    "   - To write \\mathbb{Z} in content, write: \"\\\\mathbb{Z}\" in JSON\n"
                    "   - To write \\( and \\), write: \"\\\\(\" and \"\\\\)\" in JSON\n"
                    "2. Do NOT double-escape: \\\\\\\\mathbb is WRONG, \\\\mathbb is CORRECT\n"
                    "3. Escape quotes inside strings: use \\\" for literal quotes\n"
                    "4. Avoid malformed unicode escapes (must be exactly \\uXXXX with 4 hex digits)\n\n"
                    f"{retry_variant_instruction}"
                    "Please provide your submission again using this complete schema:\n"
                    f"{retry_schema}\n\n"
                    "Respond with ONLY the JSON object, no markdown, no explanation."
                )
                
                try:
                    # Keep conversational retry context, but never replay private
                    # model thought/channel/control tokens as an assistant turn.
                    max_failed_output_chars = 2000  # ~500 tokens - enough to show error context
                    failed_output_preview = sanitize_model_output_for_retry_context(
                        llm_output,
                        max_chars=max_failed_output_chars,
                    )
                    
                    # Calculate if conversation fits in context window
                    prompt_tokens = count_tokens(prompt)
                    preview_tokens = count_tokens(failed_output_preview)
                    retry_prompt_tokens = count_tokens(retry_prompt_1)
                    conversation_tokens = prompt_tokens + preview_tokens + retry_prompt_tokens
                    max_input = rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)
                    
                    if conversation_tokens > max_input:
                        # If even truncated conversation doesn't fit, just retry with original prompt
                        logger.warning(
                            f"Submitter {self.submitter_id}: Retry conversation too large ({conversation_tokens} > {max_input}), "
                            f"using simple retry without conversation context"
                        )
                        retry_response_1 = await api_client_manager.generate_completion(
                            task_id=f"{task_id}_retry1",
                            role_id=self.role_id,
                            temperature_variant=self._generation_temperature_variant(),
                            model=self.model_name,
                            messages=[{"role": "user", "content": prompt}],  # Just retry original
                            max_tokens=self.max_output_tokens
                        )
                    else:
                        # Build conversation with truncated failed output
                        retry_response_1 = await api_client_manager.generate_completion(
                            task_id=f"{task_id}_retry1",  # Track retry attempt
                            role_id=self.role_id,
                            temperature_variant=self._generation_temperature_variant(),
                            model=self.model_name,
                            messages=[
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": failed_output_preview},
                                {"role": "user", "content": retry_prompt_1}
                            ],
                            max_tokens=self.max_output_tokens  # Respect max_tokens on retry
                        )
                    
                    if retry_response_1.get("choices"):
                        call_metadata = api_client_manager.extract_call_metadata(retry_response_1)
                        retry_output_1 = retry_response_1["choices"][0]["message"]["content"]
                        
                        try:
                            parsed = parse_json(retry_output_1)
                            valid = True
                            error = None
                            logger.info(f"Submitter {self.submitter_id}: First retry succeeded!")
                            llm_output = retry_output_1  # Use retry output for submission
                        except Exception as parse_error:
                            valid = False
                            parsed = None
                            error = str(parse_error)
                            logger.warning(f"Submitter {self.submitter_id}: First retry failed - {error}, attempting second retry")
                            
                            # Stage 2: More focused - emphasize correct escaping
                            retry_prompt_2 = (
                                "JSON parsing still failed. Focus on proper escaping.\n\n"
                                f"NEW PARSE ERROR: {error}\n\n"
                                "CRITICAL: For LaTeX in JSON, every backslash needs ONE escape:\n"
                                "- \\mathbb becomes \\\\mathbb in JSON\n"
                                "- \\( becomes \\\\( in JSON\n"
                                "- Do NOT double-escape: \\\\\\\\mathbb is WRONG\n\n"
                                f"{retry_variant_instruction}"
                                "Use this complete schema and preserve the selected response variant:\n"
                                f"{retry_schema}\n\n"
                                "Respond with ONLY the JSON, nothing else."
                            )
                            
                            try:
                                retry_output_1_preview = sanitize_model_output_for_retry_context(
                                    retry_output_1,
                                    max_chars=max_failed_output_chars,
                                )
                                
                                # Check if second retry conversation fits
                                retry2_tokens = (prompt_tokens + preview_tokens + retry_prompt_tokens + 
                                               count_tokens(retry_output_1_preview) + count_tokens(retry_prompt_2))
                                
                                if retry2_tokens > max_input:
                                    # Too large - just retry with original prompt
                                    logger.warning(
                                        f"Submitter {self.submitter_id}: Second retry conversation too large, using simple retry"
                                    )
                                    retry_response_2 = await api_client_manager.generate_completion(
                                        task_id=f"{task_id}_retry2",
                                        role_id=self.role_id,
                                        temperature_variant=self._generation_temperature_variant(),
                                        model=self.model_name,
                                        messages=[{"role": "user", "content": prompt}],
                                        max_tokens=self.max_output_tokens
                                    )
                                else:
                                    retry_response_2 = await api_client_manager.generate_completion(
                                        task_id=f"{task_id}_retry2",  # Track second retry attempt
                                        role_id=self.role_id,
                                        temperature_variant=self._generation_temperature_variant(),
                                        model=self.model_name,
                                        messages=[
                                            {"role": "user", "content": prompt},
                                            {"role": "assistant", "content": failed_output_preview},
                                            {"role": "user", "content": retry_prompt_1},
                                            {"role": "assistant", "content": retry_output_1_preview},
                                            {"role": "user", "content": retry_prompt_2}
                                        ],
                                        max_tokens=self.max_output_tokens  # Respect max_tokens on retry
                                    )
                                
                                if retry_response_2.get("choices"):
                                    call_metadata = api_client_manager.extract_call_metadata(retry_response_2)
                                    retry_output_2 = retry_response_2["choices"][0]["message"]["content"]
                                    
                                    try:
                                        parsed = parse_json(retry_output_2)
                                        valid = True
                                        error = None
                                        logger.info(f"Submitter {self.submitter_id}: Second retry succeeded!")
                                        llm_output = retry_output_2
                                    except Exception as parse_error:
                                        valid = False
                                        parsed = None
                                        error = str(parse_error)
                                        logger.warning(f"Submitter {self.submitter_id}: Second retry also failed - {error}")
                            except Exception as e:
                                logger.error(f"Submitter {self.submitter_id}: Second retry request failed - {e}")
                    else:
                        logger.warning(f"Submitter {self.submitter_id}: First retry returned no choices")
                except Exception as e:
                    logger.error(f"Submitter {self.submitter_id}: First retry request failed - {e}")
                
                # If STILL invalid after both retries, proceed to rejection
                if not valid:
                    logger.warning(f"Submitter {self.submitter_id}: Invalid JSON after all retries - {error}")
                    
                    # Determine specific error pattern for feedback
                    error_type = "unknown"
                    if "LaTeX" in error or "\\(" in llm_output or "\\mathcal" in llm_output:
                        error_type = "LaTeX notation"
                    elif "unicode" in error.lower() or "\\u" in error:
                        error_type = "malformed unicode"
                    elif "escape" in error.lower():
                        error_type = "invalid escape sequence"
                    
                    # Create detailed feedback for rejection log
                    error_feedback = (
                        f"JSON validation failed ({error_type}): {error}\n\n"
                        f"CRITICAL JSON ESCAPING RULES:\n"
                        f"1. LaTeX IS ALLOWED but must be escaped: every \\ becomes \\\\ in JSON\n"
                        f"2. Example: to write \\mathbb{{Z}}, output \"\\\\mathbb{{Z}}\" in JSON\n"
                        f"3. Do NOT double-escape: \\\\\\\\mathbb is WRONG, \\\\mathbb is CORRECT\n"
                        f"4. Unicode must be exactly \\uXXXX (4 hex digits). Examples: \\u0394, \\u03B1\n"
                        f"5. For quotes in text, use \\\\\" (escaped quote)\n"
                        f"6. Valid JSON escapes: \\\", \\\\, \\/, \\b, \\f, \\n, \\r, \\t, \\uXXXX\n\n"
                        f"Your error was: {error_type}\n"
                        f"Make sure every LaTeX backslash has ONE escape in your JSON output."
                    )
                    # Record as rejection in local memory
                    await self.local_memory.add_rejection(
                        error_feedback,
                        sanitize_model_output_for_retry_context(llm_output, max_chars=750)
                    )
                    self._increment_rejection()
                    # Notify task completed (failed but still completed)
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return None
            
            proof_metadata = {}
            if is_lean_proof_submission(parsed):
                if not system_config.lean4_enabled:
                    await self.local_memory.add_rejection(
                        "Lean proof candidate rejected before validation because Lean 4 verification is disabled. "
                        "Submit a normal brainstorm idea or enable Lean 4 before choosing `submission_type: lean_proof`.",
                        str(parsed)[:750]
                    )
                    self._increment_rejection()
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return None

                validator_model = getattr(self.coordinator, "validator_model", self.model_name) if self.coordinator else self.model_name
                validator_context = getattr(context_allocator, "validator_context_window", rag_config.validator_context_window)
                validator_max_tokens = getattr(rag_config, "validator_max_output_tokens", self.max_output_tokens)
                source_context = "\n\n".join(
                    part
                    for part in [
                        allocation.get("direct", ""),
                        allocation["rag_context"].text
                        if allocation.get("rag_context")
                        else "",
                        shared_training_content,
                    ]
                    if part
                )
                gate_result = await verify_brainstorm_proof_candidate(
                    parsed=parsed,
                    user_prompt=self.user_prompt,
                    source_context=source_context,
                    model_id=self.model_name,
                    role_id=self.role_id,
                    task_id_prefix=f"{task_id}_lean",
                    max_tokens=self.max_output_tokens,
                    validator_model=validator_model,
                    validator_context=validator_context,
                    validator_max_tokens=validator_max_tokens,
                    validator_role_id="aggregator_validator",
                    max_attempts=5,
                )
                if not gate_result.accepted:
                    await self.local_memory.add_rejection(
                        gate_result.failure_feedback,
                        str(parsed.get("lean_code") or parsed.get("submission") or parsed)[:750],
                    )
                    self._increment_rejection()
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return None

                parsed["submission"] = gate_result.submission_content
                parsed["reasoning"] = gate_result.reasoning or parsed.get("reasoning", "")
                proof_metadata = {
                    "brainstorm_lean_proof": {
                        "theorem_statement": gate_result.theorem_statement,
                        "theorem_name": gate_result.theorem_name,
                        "formal_sketch": gate_result.formal_sketch,
                        "expected_novelty_tier": gate_result.expected_novelty_tier,
                        "prompt_relevance_rationale": gate_result.prompt_relevance_rationale,
                        "novelty_rationale": gate_result.novelty_rationale,
                        "why_not_standard_known_result": gate_result.why_not_standard_known_result,
                        "lean_code": gate_result.lean_code,
                        "lean_feedback": gate_result.lean_feedback,
                        "reasoning": gate_result.reasoning,
                        "attempts": [
                            attempt.model_dump(mode="json")
                            for attempt in (gate_result.attempts or [])
                        ],
                        "attempt_count": len(gate_result.attempts or []),
                        "compile_receipt": (
                            gate_result.compile_receipt.model_dump(mode="json")
                            if gate_result.compile_receipt
                            else None
                        ),
                    }
                }

            if "submission" not in parsed or "reasoning" not in parsed:
                await self.local_memory.add_rejection(
                    "Submission JSON missing required `submission` or `reasoning` fields after proof gating.",
                    str(parsed)[:750],
                )
                self._increment_rejection()
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                return None

            # Create submission
            submission = Submission(
                submission_id=str(uuid.uuid4()),
                submitter_id=self.submitter_id,
                content=parsed["submission"],
                reasoning=parsed["reasoning"],
                chunk_size_used=chunk_size,
                metadata={
                    "chunk_size": chunk_size,
                    "rag_used": bool(allocation["rag_context"]),
                    "creativity_emphasized": creativity_emphasized,
                    "llm_call": call_metadata,
                    **proof_metadata,
                }
            )
            
            # CRITICAL: Validate submission size before sending to validator.
            # Use this submitter's configured output budget; there is no global
            # hidden fallback budget.
            from backend.shared.utils import count_tokens
            submission_tokens = count_tokens(parsed["submission"])
            max_submission_tokens = self.max_output_tokens
            if submission_tokens > max_submission_tokens:
                logger.error(
                    f"Submitter {self.submitter_id}: Generated submission is too large "
                    f"({submission_tokens} tokens > {max_submission_tokens} max). "
                    f"This indicates the model generated excessive output despite max_tokens limit. "
                    f"Rejecting submission to prevent validator overflow."
                )
                # Record as a local error (not a validator rejection)
                await self.local_memory.add_rejection(
                    f"Submission exceeded size limit: {submission_tokens} tokens (max: {max_submission_tokens}). "
                    "This may indicate a mid-generation overflow or model error.",
                    parsed["submission"][:750]
                )
                self._increment_rejection()
                # Notify task completed (failed but still completed)
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                return None
            
            self.state.total_submissions += 1
            
            # Notify task completed successfully
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            return submission
            
        except ContextAllocationError:
            raise
        except (
            FreeModelExhaustedError,
            RetryableProviderError,
            ProviderRepairRequiredError,
            LeanWorkspaceRepairRequiredError,
        ):
            # Provider and Lean lifecycle errors belong to the outer run loop, which
            # owns cooldown waiting, retry backoff, lane disablement, and terminal repair.
            raise
        except Exception as e:
            logger.error(f"Submitter {self.submitter_id} failed to generate submission: {e}")
            return None
    
    def _get_system_prompt(self) -> str:
        """Get system prompt."""
        from backend.aggregator.prompts.submitter_prompts import get_submitter_system_prompt
        return get_submitter_system_prompt(lean4_enabled=system_config.lean4_enabled)
    
    def _get_json_schema(self) -> str:
        """Get JSON schema."""
        from backend.aggregator.prompts.submitter_prompts import get_submitter_json_schema
        return get_submitter_json_schema(lean4_enabled=system_config.lean4_enabled)
    
    async def handle_acceptance(self) -> None:
        """Handle submission acceptance."""
        self.state.total_acceptances += 1
        self.state.consecutive_rejections = 0
        logger.info(f"Submitter {self.submitter_id}: Submission accepted (total: {self.state.total_acceptances})")
    
    async def handle_rejection(self, validator_summary: str, submission_content: str) -> None:
        """Handle submission rejection."""
        await self.local_memory.add_rejection(validator_summary, submission_content)
        self._increment_rejection()
        logger.info(f"Submitter {self.submitter_id}: Submission rejected (consecutive: {self.state.consecutive_rejections})")

    def _increment_rejection(self) -> None:
        """Count a rejection; a streak never wipes the rolling last-five log."""
        self.state.consecutive_rejections += 1

    def get_state(self) -> SubmitterState:
        """Get current state."""
        return self.state

