"""
Completion Reviewer Agent - Assesses brainstorm completeness.
Implements SPECIAL SELF-VALIDATION MODE where the same model validates its own assessment.

CONTEXT HANDLING:
- Uses DIRECT INJECTION FIRST, RAG SECOND principle
- Tries to inject full brainstorm database for accurate exhaustion assessment
- Falls back to RAG if database doesn't fit in context
"""
import logging
from typing import Any, Optional, Tuple, Callable

from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.model_output_contract import ModelOutputContractError
from backend.shared.utils import count_tokens
from backend.shared.config import rag_config
from backend.shared.prompt_feedback_budget import fit_prompt_with_feedback
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity
from backend.shared.models import CompletionReviewResult
from backend.autonomous.prompts.completion_prompts import (
    build_completion_review_prompt,
    build_completion_self_validation_prompt
)
from backend.autonomous.memory.autonomous_rejection_logs import autonomous_rejection_logs
from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager
from backend.autonomous.agents.output_contract import (
    json_object,
    optional_text,
    parse_with_contract_retry,
    report_model_output_contract_failure,
    require_bool,
    require_choice,
    require_text,
    response_text,
)

logger = logging.getLogger(__name__)

_ASSESSMENT_SHAPE = """{
  "decision": "continue_brainstorm | write_paper",
  "reasoning": "string",
  "suggested_additions": "string (optional)"
}"""

_SELF_VALIDATION_SHAPE = """{
  "validated": true | false,
  "reasoning": "string"
}"""


def _parse_assessment(data: Any, *, role: str) -> CompletionReviewResult:
    data = json_object(data, role=role)
    return CompletionReviewResult(
        decision=require_choice(
            data,
            "decision",
            ("continue_brainstorm", "write_paper"),
            role=role,
            case_insensitive=True,
        ),
        reasoning=require_text(data, "reasoning", role=role),
        suggested_additions=optional_text(data, "suggested_additions", role=role),
    )


def _parse_self_validation(data: Any, *, role: str) -> Tuple[bool, dict]:
    data = json_object(data, role=role)
    validated = require_bool(data, "validated", role=role)
    require_text(data, "reasoning", role=role)
    return validated, data


class CompletionReviewerAgent:
    """
    Agent that assesses brainstorm completeness.
    Uses SPECIAL SELF-VALIDATION MODE - same model validates its own assessment.
    
    Context handling:
    - Direct injects full brainstorm database when it fits
    - Uses RAG retrieval when database exceeds context limits
    - NEVER truncates (would lose critical information for exhaustion assessment)
    """
    
    def __init__(
        self,
        model_id: str,
        context_window: int = 0,
        max_output_tokens: int = 0
    ):
        self.model_id = model_id
        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "autonomous_completion_reviewer"
        self.task_tracking_callback: Optional[Callable] = None
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"agg_sub1_{self.task_sequence:03d}"
    
    def _calculate_available_context(self) -> int:
        """Calculate available tokens for brainstorm database content."""
        # Reserve the user-configured output budget; prompt overhead is checked by
        # the normal prompt-size validation path instead of a hidden fixed cap.
        reserved_tokens = self.max_output_tokens
        from backend.shared.token_calibration import token_calibration

        available = token_calibration.adjusted_context_window(self.context_window) - reserved_tokens
        if available <= 0:
            available = self.context_window - reserved_tokens
        return max(available, 0)

    def _context_overflow(
        self, noun: str, prompt_tokens: int, max_input_tokens: int
    ) -> ProviderContextLengthError:
        """Typed overflow for a review prompt that cannot fit its input budget.

        It follows the workflow's context-overflow stop, never a self-validation
        decision, durable completion feedback, or a quiet retry.
        """
        config = api_client_manager.get_role_config(self.role_id)
        return ProviderContextLengthError(
            f"{noun} prompt ({prompt_tokens} tokens) exceeds the configured "
            f"input budget ({max_input_tokens} tokens).",
            route=ProviderRouteIdentity(
                provider=config.provider if config else "",
                model=self.model_id,
                role_id=self.role_id,
            ),
            required_tokens=prompt_tokens,
        )

    async def review_completion(
        self,
        user_research_prompt: str,
        topic_id: str,
        topic_prompt: str,
        brainstorm_database: str,
        submission_count: int
    ) -> Tuple[Optional[CompletionReviewResult], bool]:
        """
        Perform completion review with self-validation.
        
        Args:
            user_research_prompt: The user's high-level research goal
            topic_id: Current brainstorm topic ID
            topic_prompt: The brainstorm topic prompt
            brainstorm_database: Full content of brainstorm database
            submission_count: Number of accepted submissions
        
        Returns:
            Tuple of (CompletionReviewResult or None, is_validated: bool)
        """
        # Prepare brainstorm context with proper direct injection / RAG handling
        brainstorm_context, used_rag = await self._prepare_brainstorm_context(
            topic_id,
            brainstorm_database,
            user_research_prompt
        )
        
        # Step 1: Generate completion assessment
        assessment = await self._generate_assessment(
            user_research_prompt,
            topic_id,
            topic_prompt,
            brainstorm_context,
            submission_count,
            used_rag
        )
        
        if assessment is None:
            logger.error("CompletionReviewer: Failed to generate assessment")
            return None, False
        
        # Step 2: Self-validate the assessment (SPECIAL SELF-VALIDATION MODE)
        is_validated = await self._self_validate(
            user_research_prompt,
            topic_prompt,
            brainstorm_context,
            assessment,
            used_rag
        )
        
        if is_validated is None:
            # Rule-defined fallback: a self-validation that produced no usable
            # decision (a reply that broke its contract after one retry, or an
            # internal error) continues the brainstorm. It is not a semantic
            # self-validation decision, so nothing is written into durable
            # completion feedback.
            logger.info(
                "CompletionReviewer: Self-validation produced no usable decision - "
                "continuing brainstorm (rule-defined fallback)"
            )
            return CompletionReviewResult(
                decision="continue_brainstorm",
                reasoning=(
                    "Self-validation produced no usable decision; continuing the "
                    "brainstorm as the rule-defined fallback."
                ),
                suggested_additions="",
            ), False

        if not is_validated:
            # Log feedback that assessment was not validated
            await autonomous_rejection_logs.add_completion_feedback(
                topic_id=topic_id,
                decision=assessment.decision,
                reasoning=f"SELF-VALIDATION FAILED: {assessment.reasoning}",
                suggested_additions=assessment.suggested_additions
            )
            logger.info("CompletionReviewer: Self-validation FAILED - defaulting to continue")
            # Return a continue_brainstorm result when self-validation fails
            return CompletionReviewResult(
                decision="continue_brainstorm",
                reasoning="Self-validation failed - continuing brainstorm to be safe",
                suggested_additions=assessment.suggested_additions
            ), False
        
        # Log successful completion feedback
        if assessment.decision == "continue_brainstorm":
            await autonomous_rejection_logs.add_completion_feedback(
                topic_id=topic_id,
                decision=assessment.decision,
                reasoning=assessment.reasoning,
                suggested_additions=assessment.suggested_additions
            )
        
        return assessment, True
    
    async def _prepare_brainstorm_context(
        self,
        topic_id: str,
        brainstorm_database: str,
        query: str
    ) -> Tuple[str, bool]:
        """
        Prepare brainstorm context using DIRECT INJECTION FIRST, RAG SECOND.
        
        Returns:
            Tuple of (context_string, used_rag_boolean)
        """
        available_tokens = self._calculate_available_context()
        db_tokens = count_tokens(brainstorm_database)
        
        if db_tokens <= available_tokens:
            # Database fits - use direct injection (preferred for exhaustion assessment)
            logger.info(f"CompletionReviewer: Direct injection of brainstorm ({db_tokens} tokens <= {available_tokens} available)")
            return brainstorm_database, False
        else:
            # Database doesn't fit - use RAG
            logger.info(f"CompletionReviewer: Using RAG for brainstorm ({db_tokens} tokens > {available_tokens} available)")
            
            # Get brainstorm via RAG manager (handles indexing and retrieval)
            context, used_rag = await autonomous_rag_manager.get_brainstorm_context(
                topic_id,
                max_tokens=available_tokens,
                query=query
            )
            
            # Add note about RAG usage for model awareness
            if used_rag:
                context = f"[NOTE: Brainstorm database is large ({db_tokens} tokens). Showing RAG-retrieved relevant sections. " \
                         f"Total submissions: {brainstorm_database.count('Submission')} or more]\n\n{context}"
            
            return context, used_rag
    
    async def _generate_assessment(
        self,
        user_research_prompt: str,
        topic_id: str,
        topic_prompt: str,
        brainstorm_context: str,
        submission_count: int,
        used_rag: bool
    ) -> Optional[CompletionReviewResult]:
        """Generate the initial completion assessment."""
        try:
            max_input_tokens = rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)
            feedback_entries = await autonomous_rejection_logs.get_completion_feedback(topic_id)

            def build_prompt(entries):
                return build_completion_review_prompt(
                    user_research_prompt=user_research_prompt,
                    topic_prompt=topic_prompt,
                    brainstorm_database=brainstorm_context,
                    submission_count=submission_count,
                    completion_feedback=autonomous_rejection_logs.render_completion_feedback(entries),
                )

            fit = fit_prompt_with_feedback(
                feedback_entries,
                build_prompt=build_prompt,
                available_tokens=max_input_tokens,
            )
            prompt = fit.prompt
            retained_feedback = fit.retained_entries
            prompt_tokens = fit.prompt_tokens
            from backend.shared.solution_path.integration import with_budgeted_solver_plan
            prompt = with_budgeted_solver_plan(
                prompt,
                getattr(self, "solution_path_manager", None),
                max_input_tokens,
            )
            prompt_tokens = count_tokens(prompt)
            
            task_id = self.get_current_task_id()
            await api_client_manager.prewarm_assistant_memory_context(
                task_id=task_id,
                role_id=self.role_id,
                prompt=prompt,
            )

            if prompt_tokens > max_input_tokens:
                logger.error(f"CompletionReviewer: Prompt ({prompt_tokens} tokens) exceeds input limit ({max_input_tokens})")
                raise self._context_overflow(
                    "Completion review", prompt_tokens, max_input_tokens
                )
            
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Call LLM via api_client_manager (handles boost and fallback)
            logger.info(f"CompletionReviewer: Generating assessment with model {self.model_id} "
                       f"(prompt={prompt_tokens}t, RAG={used_rag}, task_id={task_id})")
            
            while True:
                try:
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.model_id,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.max_output_tokens,
                        _moto_context_shed_pending=len(retained_feedback) > 1,
                    )
                    break
                except ProviderContextLengthError:
                    if len(retained_feedback) <= 1:
                        raise
                    retained_feedback = retained_feedback[1:]
                    prompt = build_prompt(retained_feedback)
            
            try:
                assessment = await parse_with_contract_retry(
                    response_text(response),
                    lambda data: _parse_assessment(data, role=self.role_id),
                    prompt=prompt,
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_id,
                    context_window=self.context_window,
                    max_output_tokens=self.max_output_tokens,
                    response_noun="completion assessment",
                    response_shape=_ASSESSMENT_SHAPE,
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    self.role_id,
                    exc,
                    task_id=task_id,
                    model=self.model_id,
                    outcome="No completion decision was made; the brainstorm continues.",
                )
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                return None

            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return assessment

        except FreeModelExhaustedError:
            raise
        except RetryableProviderError:
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"CompletionReviewer: Error generating assessment: {e}")
            if self.task_tracking_callback and 'task_id' in dir():
                self.task_tracking_callback("completed", task_id)
            return None
    
    async def _self_validate(
        self,
        user_research_prompt: str,
        topic_prompt: str,
        brainstorm_context: str,
        assessment: CompletionReviewResult,
        used_rag: bool
    ) -> Optional[bool]:
        """
        SPECIAL SELF-VALIDATION MODE.
        The same model validates its own completion assessment.

        Uses the same brainstorm context (direct or RAG) as the assessment phase.

        Returns the self-validation decision, or None when the reply did not match
        its JSON contract after one bounded retry (not a semantic decision).
        """
        try:
            # Convert assessment to dict
            original_assessment = {
                "decision": assessment.decision,
                "reasoning": assessment.reasoning,
                "suggested_additions": assessment.suggested_additions
            }
            
            # Build self-validation prompt with same context
            prompt = build_completion_self_validation_prompt(
                user_research_prompt=user_research_prompt,
                topic_prompt=topic_prompt,
                brainstorm_database=brainstorm_context,  # Use prepared context (may be RAG)
                original_assessment=original_assessment
            )
            from backend.shared.solution_path.integration import with_validator_hook
            max_input_tokens = rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)
            prompt = with_validator_hook(
                prompt,
                getattr(self, "solution_path_manager", None),
                max_input_tokens=max_input_tokens,
            )
            
            # Validate prompt size before sending
            prompt_tokens = count_tokens(prompt)
            
            if prompt_tokens > max_input_tokens:
                logger.error(f"CompletionReviewer: Self-validation prompt ({prompt_tokens} tokens) exceeds input limit")
                raise self._context_overflow(
                    "Completion self-validation", prompt_tokens, max_input_tokens
                )
            
            # Generate task ID for self-validation tracking
            task_id = self.get_current_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Call SAME LLM for self-validation via api_client_manager
            logger.info(f"CompletionReviewer: Self-validating with SAME model {self.model_id} "
                       f"(prompt={prompt_tokens}t, RAG={used_rag}, task_id={task_id})")
            
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=self.role_id,  # Use same role_id for self-validation
                model=self.model_id,  # SAME MODEL - critical for self-validation
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_output_tokens,
            )
            
            try:
                validated, data = await parse_with_contract_retry(
                    response_text(response),
                    lambda parsed: _parse_self_validation(parsed, role=self.role_id),
                    prompt=prompt,
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_id,
                    context_window=self.context_window,
                    max_output_tokens=self.max_output_tokens,
                    response_noun="self-validation decision",
                    response_shape=_SELF_VALIDATION_SHAPE,
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    self.role_id,
                    exc,
                    task_id=task_id,
                    model=self.model_id,
                    outcome=(
                        "Self-validation was not resolved; the brainstorm continues "
                        "(rule-defined fallback) and no completion feedback was recorded."
                    ),
                )
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                return None

            from backend.shared.solution_path.integration import enqueue_optional_update
            await enqueue_optional_update(
                data,
                getattr(self, "solution_path_manager", None),
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="completion_self_validation",
                source_decision="accept" if validated else "reject",
            )

            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)

            logger.info(f"CompletionReviewer: Self-validation result: validated={validated}")
            return validated

        except FreeModelExhaustedError:
            raise
        except RetryableProviderError:
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            # An internal error is no self-validation decision: it is never
            # recorded as a failed self-validation in durable completion feedback.
            logger.error(f"CompletionReviewer: Error in self-validation: {e}")
            if self.task_tracking_callback and 'task_id' in dir():
                self.task_tracking_callback("completed", task_id)
            return None
    
    async def check_early_completion_trigger(
        self,
        consecutive_rejections: int,
        submitter_exhaustion_signals: int
    ) -> bool:
        """
        Check if early completion review should be triggered.
        
        Args:
            consecutive_rejections: Number of consecutive rejections across all submitters
            submitter_exhaustion_signals: Number of submitters signaling exhaustion
        
        Returns:
            True if early completion review should be triggered
        """
        # Trigger on 10+ consecutive rejections
        if consecutive_rejections >= 10:
            logger.info(f"CompletionReviewer: Early trigger - {consecutive_rejections} consecutive rejections")
            return True
        
        # Trigger on 2+ submitter exhaustion signals
        if submitter_exhaustion_signals >= 2:
            logger.info(f"CompletionReviewer: Early trigger - {submitter_exhaustion_signals} submitters signaling exhaustion")
            return True
        
        return False

