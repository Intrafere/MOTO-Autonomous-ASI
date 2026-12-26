"""
Answer Format Selector Agent - Phase 2 of Tier 3 Final Answer Generation.

Selects whether the final answer should be:
- SHORT FORM: A single comprehensive paper directly answering the user's question
- LONG FORM: A curated volume/collection of papers with introduction and conclusion

CRITICAL: Operates ONLY on Tier 2 papers, NOT on Tier 1 brainstorm databases.

NO RAG BY DESIGN: This agent makes a strategic format decision using only the certainty
assessment result and paper metadata summaries (titles/abstracts). Full paper content
is not needed to decide short-form vs long-form — that's a structural question about
the research landscape, not a content-deep analysis.
"""
import logging
from typing import Optional, List, Dict, Any, Callable, Tuple

from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.model_error_utils import (
    is_non_retryable_model_error,
    is_transient_model_call_error,
)
from backend.shared.model_output_contract import (
    ModelOutputContractError,
    is_model_output_contract_error,
)
from backend.shared.utils import count_tokens
from backend.shared.config import rag_config
from backend.shared.models import AnswerFormatSelection, CertaintyAssessment
from backend.shared.prompt_feedback_budget import fit_prompt_with_feedback
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity
from backend.autonomous.prompts.final_answer_prompts import (
    build_format_selection_prompt,
    build_format_validation_prompt
)
from backend.autonomous.memory.final_answer_memory import final_answer_memory
from backend.autonomous.agents.output_contract import (
    ContractFailurePacer,
    json_object,
    parse_with_contract_retry,
    never_stop,
    report_model_output_contract_failure,
    require_choice,
    require_text,
    response_text,
)

logger = logging.getLogger(__name__)

_SELECTION_SHAPE = """{
  "answer_format": "short_form | long_form",
  "reasoning": "string"
}"""

_VALIDATION_SHAPE = """{
  "decision": "accept | reject",
  "reasoning": "string"
}"""


def _parse_validation(data: Any, *, role: str) -> Tuple[str, str, Dict[str, Any]]:
    data = json_object(data, role=role)
    decision = require_choice(data, "decision", ("accept", "reject"), role=role)
    return decision, require_text(data, "reasoning", role=role), data


def _parse_selection(data: Any, *, role: str) -> AnswerFormatSelection:
    data = json_object(data, role=role)
    return AnswerFormatSelection(
        answer_format=require_choice(
            data, "answer_format", ("short_form", "long_form"), role=role
        ),
        reasoning=require_text(data, "reasoning", role=role),
    )


def _is_tier3_model_call_failure(exc: Exception) -> bool:
    if is_model_output_contract_error(exc):
        return False
    message = str(exc or "").lower()
    return (
        isinstance(exc, RetryableProviderError)
        or is_non_retryable_model_error(exc)
        or is_transient_model_call_error(exc)
        or "upstream provider timeout" in message
        or "response missing 'choices'" in message
        or "no api key" in message
    )


def _context_overflow(
    noun: str,
    *,
    role_id: str,
    model: str,
    prompt_tokens: int,
    max_input_tokens: int,
) -> ProviderContextLengthError:
    """Typed overflow for a Tier 3 prompt that cannot fit its role's input budget.

    It is never a rejection and never uses up one of the fixed tries.
    """
    config = api_client_manager.get_role_config(role_id)
    return ProviderContextLengthError(
        f"{noun} prompt ({prompt_tokens} tokens) exceeds the configured "
        f"input budget ({max_input_tokens} tokens).",
        route=ProviderRouteIdentity(
            provider=config.provider if config else "",
            model=model,
            role_id=role_id,
        ),
        required_tokens=prompt_tokens,
    )


class AnswerFormatSelector:
    """
    Agent that selects the format for the final answer (short vs long form).
    
    Phase 2 of Tier 3 workflow:
    1. Review certainty assessment from Phase 1
    2. Consider number and diversity of papers
    3. Select short_form or long_form
    4. Get selection validated
    5. Retry on rejection with feedback
    """
    
    MAX_RETRIES = 10  # Maximum retries with rejection feedback
    
    def __init__(
        self,
        submitter_model: str,
        validator_model: str,
        context_window: int = 0,
        max_output_tokens: int = 0,
        validator_context_window: Optional[int] = None,
        validator_max_output_tokens: Optional[int] = None,
    ):
        self.submitter_model = submitter_model
        self.validator_model = validator_model
        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        self.validator_context_window = validator_context_window or context_window
        self.validator_max_output_tokens = validator_max_output_tokens or max_output_tokens
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "autonomous_format_selector"
        self.task_tracking_callback: Optional[Callable] = None
        # Bound to the owning workflow's stop state so contract backoff ends on Stop.
        self.should_stop: Callable[[], bool] = never_stop
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"agg_sub1_{self.task_sequence:03d}"
    
    def _calculate_max_input_tokens(self) -> int:
        """Calculate available tokens for input prompt."""
        return rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)

    def _calculate_validator_max_input_tokens(self) -> int:
        """Calculate available tokens for validator prompts."""
        return rag_config.get_available_input_tokens(
            self.validator_context_window,
            self.validator_max_output_tokens,
        )
    
    async def select_format(
        self,
        user_research_prompt: str,
        certainty_assessment: CertaintyAssessment,
        all_papers: List[Dict[str, Any]]
    ) -> Optional[AnswerFormatSelection]:
        """
        Complete format selection workflow with validation loop.
        
        Args:
            user_research_prompt: The user's original research question
            certainty_assessment: Result from Phase 1
            all_papers: List of all Tier 2 papers with metadata
        
        Returns:
            Validated AnswerFormatSelection or None if failed
        """
        if not all_papers:
            # No papers - default to short form
            logger.warning("AnswerFormatSelector: No papers available, defaulting to short_form")
            selection = AnswerFormatSelection(
                answer_format="short_form",
                reasoning="No research papers available. A short form answer will address the question based on available knowledge."
            )
            await final_answer_memory.set_answer_format(selection)
            return selection
        
        logger.info(f"AnswerFormatSelector: Starting format selection "
                   f"(certainty: {certainty_assessment.certainty_level}, papers: {len(all_papers)})")
        
        attempt = 0
        rejection_entries = tuple((await final_answer_memory.get_rejections("format"))[-5:])
        # A selection whose validator reply was unusable is validated again rather
        # than regenerated or recorded as a rejection.
        pending_selection: Optional[AnswerFormatSelection] = None
        contract_pacer = ContractFailurePacer(self.should_stop)

        while attempt < self.MAX_RETRIES:
            attempt += 1
            logger.info(f"AnswerFormatSelector: Selection attempt {attempt}/{self.MAX_RETRIES}")

            # Generate selection
            selection = pending_selection
            pending_selection = None
            if selection is None:
                try:
                    selection = await self._generate_selection(
                        user_research_prompt,
                        certainty_assessment,
                        all_papers,
                        rejection_entries
                    )
                except ModelOutputContractError as exc:
                    await report_model_output_contract_failure(
                        self.role_id,
                        exc,
                        model=self.submitter_model,
                        outcome="No answer format was proposed; format selection runs again.",
                    )
                    await contract_pacer.after_failure(self.role_id)
                    if self.should_stop():
                        return None
                    # A contract failure is operational: it never uses up one of the
                    # fixed tries, so re-asks continue until a usable reply or Stop.
                    attempt -= 1
                    continue
                contract_pacer.reset()

            if selection is None:
                logger.error(f"AnswerFormatSelector: Failed to generate selection (attempt {attempt})")
                continue

            # Validate selection
            try:
                is_valid, feedback = await self._validate_selection(
                    user_research_prompt,
                    certainty_assessment,
                    all_papers,
                    selection
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    f"{self.role_id}_validator",
                    exc,
                    model=self.validator_model,
                    outcome=(
                        "The answer format was not judged and will be validated again; "
                        "no rejection was recorded."
                    ),
                )
                pending_selection = selection
                await contract_pacer.after_failure(f"{self.role_id}_validator")
                if self.should_stop():
                    return None
                # A contract failure is operational: it never uses up one of the
                # fixed tries, so re-asks continue until a usable reply or Stop.
                attempt -= 1
                continue
            contract_pacer.reset()

            if is_valid:
                logger.info(f"AnswerFormatSelector: Format validated: {selection.answer_format}")
                await final_answer_memory.set_answer_format(selection)
                return selection
            else:
                # Log rejection and prepare for retry
                logger.info(f"AnswerFormatSelector: Selection rejected: {feedback[:100]}...")
                await final_answer_memory.add_rejection(
                    phase="format",
                    rejection_summary=feedback,
                    submission_preview=f"Format: {selection.answer_format}, Reasoning: {selection.reasoning[:400]}"
                )
                rejection_entries = tuple((await final_answer_memory.get_rejections("format"))[-5:])
        
        logger.error(f"AnswerFormatSelector: Failed after {self.MAX_RETRIES} attempts")
        return None
    
    async def _generate_selection(
        self,
        user_research_prompt: str,
        certainty_assessment: CertaintyAssessment,
        all_papers: List[Dict[str, Any]],
        rejection_entries=(),
    ) -> Optional[AnswerFormatSelection]:
        """Generate format selection."""
        try:
            max_input = self._calculate_max_input_tokens()
            from backend.shared.solution_path.integration import with_budgeted_solver_plan

            def build_prompt(entries):
                prompt = build_format_selection_prompt(
                    user_research_prompt=user_research_prompt,
                    papers_summary=all_papers,
                    certainty_assessment=certainty_assessment.model_dump(),
                    rejection_context=final_answer_memory.render_rejection_context(
                        "format", entries
                    ),
                )
                return with_budgeted_solver_plan(
                    prompt, getattr(self, "solution_path_manager", None), max_input
                )

            fit = fit_prompt_with_feedback(
                rejection_entries,
                build_prompt=build_prompt,
                available_tokens=max_input,
            )
            prompt = fit.prompt
            retained_rejections = fit.retained_entries
            
            task_id = self.get_current_task_id()
            await api_client_manager.prewarm_assistant_memory_context(
                task_id=task_id,
                role_id=self.role_id,
                prompt=prompt,
            )

            # Validate prompt size
            prompt_tokens = fit.prompt_tokens
            
            if prompt_tokens > max_input:
                logger.error(f"AnswerFormatSelector: Prompt too large ({prompt_tokens} > {max_input})")
                raise _context_overflow(
                    "Answer format selection",
                    role_id=self.role_id,
                    model=self.submitter_model,
                    prompt_tokens=prompt_tokens,
                    max_input_tokens=max_input,
                )
            
            self.task_sequence += 1
            
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            logger.info(f"AnswerFormatSelector: Generating selection (prompt={prompt_tokens}t, task_id={task_id})")
            
            while True:
                try:
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.submitter_model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.max_output_tokens,
                        _moto_context_shed_pending=len(retained_rejections) > 1,
                    )
                    break
                except ProviderContextLengthError:
                    if len(retained_rejections) <= 1:
                        raise
                    retained_rejections = retained_rejections[1:]
                    prompt = build_prompt(retained_rejections)
            
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)

            return await parse_with_contract_retry(
                response_text(response),
                lambda parsed: _parse_selection(parsed, role=self.role_id),
                prompt=prompt,
                task_id=task_id,
                role_id=self.role_id,
                model=self.submitter_model,
                context_window=self.context_window,
                max_output_tokens=self.max_output_tokens,
                response_noun="answer format selection",
                response_shape=_SELECTION_SHAPE,
            )

        except FreeModelExhaustedError:
            raise
        except ModelOutputContractError:
            raise
        except Exception as e:
            if _is_tier3_model_call_failure(e):
                raise
            logger.error(f"AnswerFormatSelector: Error generating selection: {e}")
            return None
    
    async def _validate_selection(
        self,
        user_research_prompt: str,
        certainty_assessment: CertaintyAssessment,
        all_papers: List[Dict[str, Any]],
        selection: AnswerFormatSelection
    ) -> tuple[bool, str]:
        """
        Validate the format selection.
        
        Returns:
            Tuple of (is_valid, feedback_if_rejected)

        Raises:
            ModelOutputContractError: the validator reply did not match its JSON
                contract after one bounded retry (not a semantic rejection).
            ProviderContextLengthError: the validation prompt cannot fit the
                validator's input budget (not a semantic rejection).

        Provider and internal failures propagate as they are: they are never
        recorded as a rejection.
        """
        validator_role = f"{self.role_id}_validator"
        # Build validation prompt
        prompt = build_format_validation_prompt(
            user_research_prompt=user_research_prompt,
            papers_summary=all_papers,
            certainty_assessment=certainty_assessment.model_dump(),
            format_selection=selection.model_dump()
        )
        from backend.shared.solution_path.integration import with_validator_hook
        max_input = self._calculate_validator_max_input_tokens()
        prompt = with_validator_hook(
            prompt,
            getattr(self, "solution_path_manager", None),
            max_input_tokens=max_input,
        )

        # Validate prompt size
        prompt_tokens = count_tokens(prompt)

        if prompt_tokens > max_input:
            logger.error(f"AnswerFormatSelector: Validation prompt too large ({prompt_tokens} > {max_input})")
            raise _context_overflow(
                "Answer format validation",
                role_id=validator_role,
                model=self.validator_model,
                prompt_tokens=prompt_tokens,
                max_input_tokens=max_input,
            )

        # Generate task ID
        task_id = self.get_current_task_id()
        self.task_sequence += 1

        if self.task_tracking_callback:
            self.task_tracking_callback("started", task_id)

        logger.info(f"AnswerFormatSelector: Validating selection (task_id={task_id})")

        response = await api_client_manager.generate_completion(
            task_id=task_id,
            role_id=validator_role,
            model=self.validator_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.validator_max_output_tokens,
        )

        if self.task_tracking_callback:
            self.task_tracking_callback("completed", task_id)

        decision, reasoning, data = await parse_with_contract_retry(
            response_text(response),
            lambda parsed: _parse_validation(parsed, role=validator_role),
            prompt=prompt,
            task_id=task_id,
            role_id=validator_role,
            model=self.validator_model,
            context_window=self.validator_context_window,
            max_output_tokens=self.validator_max_output_tokens,
            response_noun="validation decision",
            response_shape=_VALIDATION_SHAPE,
        )
        from backend.shared.solution_path.integration import enqueue_optional_update
        await enqueue_optional_update(
            data,
            getattr(self, "solution_path_manager", None),
            proposer_role=validator_role,
            source_task_id=task_id,
            source_phase="answer_format_validation",
            source_decision=decision,
        )

        return decision == "accept", reasoning

