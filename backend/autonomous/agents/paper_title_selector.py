"""
Paper Title Selector Agent - Selects titles for papers.

NO RAG BY DESIGN: This agent selects a title based on brainstorm SUMMARY (not full DB),
existing paper titles/abstracts from this brainstorm, and reference paper metadata.
All inputs are compact summaries that fit in direct injection. The full brainstorm
content is not needed — a summary is sufficient to choose an appropriate title.
"""
import asyncio
import logging
from typing import Optional, Dict, Any, List, Tuple, Callable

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
from backend.shared.models import PaperTitleSelection
from backend.shared.prompt_feedback_budget import fit_prompt_with_feedback
from backend.shared.provider_errors import ProviderContextLengthError
from backend.shared.utils import count_tokens
from backend.shared.config import rag_config
from backend.autonomous.prompts.paper_title_prompts import (
    build_paper_title_prompt,
    build_paper_title_validation_prompt
)
from backend.autonomous.agents.output_contract import (
    ContractFailurePacer,
    json_object,
    parse_with_contract_retry,
    report_model_output_contract_failure,
    require_choice,
    require_text,
    response_text,
)

logger = logging.getLogger(__name__)

_TITLE_SHAPE = """{
  "paper_title": "string",
  "reasoning": "string"
}"""

_TITLE_VALIDATION_SHAPE = """{
  "decision": "accept | reject",
  "reasoning": "string"
}"""

TITLE_VALIDATOR_ROLE_ID = "autonomous_paper_title_validator"


def _parse_title(data: Any, *, role: str) -> PaperTitleSelection:
    data = json_object(data, role=role)
    return PaperTitleSelection(
        paper_title=require_text(data, "paper_title", role=role),
        reasoning=require_text(data, "reasoning", role=role),
    )


def _parse_title_validation(data: Any, *, role: str) -> Tuple[str, str, Dict[str, Any]]:
    data = json_object(data, role=role)
    decision = require_choice(
        data, "decision", ("accept", "reject"), role=role, case_insensitive=True
    )
    return decision, require_text(data, "reasoning", role=role), data


def _is_title_model_call_failure(exc: Exception) -> bool:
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
        or "exceeds context" in message
        or "exceeds the configured" in message
    )


class PaperTitleSelectorAgent:
    """
    Agent that selects titles for papers.
    Title is validated before acceptance.
    """
    
    def __init__(
        self,
        model_id: str,
        validator_model_id: str,
        context_window: int = 0,
        max_output_tokens: int = 0,
        validator_context_window: Optional[int] = None,
        validator_max_output_tokens: Optional[int] = None,
    ):
        self.model_id = model_id
        self.validator_model_id = validator_model_id
        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        self.validator_context_window = validator_context_window or context_window
        self.validator_max_output_tokens = validator_max_output_tokens or max_output_tokens
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "autonomous_paper_title_selector"
        self.task_tracking_callback: Optional[Callable] = None
        # Failure behind the latest empty title generation; its typed route
        # identity (when present) attributes the retry activity.
        self._last_generation_error: Optional[BaseException] = None
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"agg_sub1_{self.task_sequence:03d}"

    def get_current_validation_task_id(self) -> str:
        """Get a validator-routed task ID for title validation."""
        return f"agg_val_{self.task_sequence:03d}"
    
    async def select_title(
        self,
        user_research_prompt: str,
        topic_prompt: str,
        brainstorm_summary: str,
        existing_papers_from_brainstorm: List[Dict[str, Any]],
        reference_papers: List[Dict[str, Any]] = None,
        candidate_titles: str = "",
        stop_event: Optional[asyncio.Event] = None
    ) -> Optional[str]:
        """
        Select and validate a paper title.
        Retries indefinitely until a valid title is accepted or stop_event is set.
        Rejection feedback from each attempt is threaded into the next generation call
        so the model can correct its mistakes.

        Args:
            candidate_titles: Pre-validated candidate titles from exploration phase.
            stop_event: If provided, the loop exits when the event is set (user stop).

        Returns:
            Validated paper title, or None only if stop_event was set before success.
        """
        rejection_history: List[str] = []
        attempt = 0
        # A title whose validator reply was unusable is re-validated, not regenerated
        # or recorded as a rejection.
        pending_selection: Optional[PaperTitleSelection] = None
        contract_pacer = ContractFailurePacer(
            stop_event.is_set if stop_event is not None else None
        )

        while True:
            # Honour user stop before each attempt
            if stop_event is not None and stop_event.is_set():
                logger.info("PaperTitleSelector: Stop event set - exiting title selection")
                return None

            attempt += 1
            logger.info(f"PaperTitleSelector: Attempt {attempt}")

            # Generate title selection (pass feedback so model learns from failures)
            selection = pending_selection
            pending_selection = None
            if selection is None:
                try:
                    selection = await self._generate_title(
                        user_research_prompt,
                        topic_prompt,
                        brainstorm_summary,
                        existing_papers_from_brainstorm,
                        reference_papers,
                        rejection_feedback_entries=tuple(rejection_history[-5:]),
                        rejection_attempt=attempt,
                        candidate_titles=candidate_titles
                    )
                except ModelOutputContractError as exc:
                    await report_model_output_contract_failure(
                        self.role_id,
                        exc,
                        model=self.model_id,
                        outcome="No title was proposed; title selection runs again.",
                    )
                    await contract_pacer.after_failure(self.role_id)
                    continue
                contract_pacer.reset()

            if selection is None:
                logger.error("PaperTitleSelector: Failed to generate title - will retry")
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "configured_role",
                        "provider_label": "Configured title provider",
                        "role_id": self.role_id,
                        "retry_attempt": attempt,
                        "retry_after_seconds": 5,
                        "reason": "title_generation_failed",
                        "activity_category": "workflow",
                        "activity_classification": "operational",
                    },
                    role_id=self.role_id,
                    should_stop=(stop_event.is_set if stop_event is not None else None),
                    error=self._last_generation_error,
                )
                continue

            # Validate title
            try:
                is_valid, rejection_reason = await self._validate_title(
                    user_research_prompt,
                    topic_prompt,
                    brainstorm_summary,
                    existing_papers_from_brainstorm,
                    reference_papers,
                    selection.paper_title,
                    selection.reasoning
                )
            except ModelOutputContractError as exc:
                await report_model_output_contract_failure(
                    TITLE_VALIDATOR_ROLE_ID,
                    exc,
                    model=self.validator_model_id,
                    outcome=(
                        "The proposed title was not judged and will be validated again; "
                        "no rejection was recorded."
                    ),
                )
                pending_selection = selection
                await contract_pacer.after_failure(TITLE_VALIDATOR_ROLE_ID)
                continue
            contract_pacer.reset()

            if is_valid:
                logger.info(f"PaperTitleSelector: Title accepted: '{selection.paper_title}'")
                return selection.paper_title
            else:
                logger.info(
                    f"PaperTitleSelector: Title rejected (attempt {attempt}): {rejection_reason}"
                )
                rejection_history.append(
                    f"Title '{selection.paper_title}' was rejected because: {rejection_reason}"
                )
                await api_client_manager.emit_and_wait_for_retry(
                    {
                        "provider": "configured_role",
                        "provider_label": "Configured title provider",
                        "role_id": self.role_id,
                        "retry_attempt": attempt,
                        "retry_after_seconds": 2,
                        "reason": "semantic_title_rejection",
                        "error_summary": rejection_reason,
                        "message": (
                            "Paper title was rejected with validator feedback; "
                            f"selection will retry after a 2-second delay (attempt {attempt})."
                        ),
                        "activity_category": "workflow",
                        "activity_classification": "informational",
                    },
                    role_id=self.role_id,
                    should_stop=(stop_event.is_set if stop_event is not None else None),
                )
    
    async def _generate_title(
        self,
        user_research_prompt: str,
        topic_prompt: str,
        brainstorm_summary: str,
        existing_papers_from_brainstorm: List[Dict[str, Any]],
        reference_papers: List[Dict[str, Any]] = None,
        rejection_feedback: str = "",
        rejection_feedback_entries: Tuple[str, ...] = (),
        rejection_attempt: int = 1,
        candidate_titles: str = ""
    ) -> Optional[PaperTitleSelection]:
        """Generate a paper title selection."""
        self._last_generation_error = None
        try:
            max_input_tokens = rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)

            feedback_entries = tuple(rejection_feedback_entries)
            if not feedback_entries and rejection_feedback:
                feedback_entries = (rejection_feedback,)
            prompt_existing_papers = existing_papers_from_brainstorm
            prompt_brainstorm_summary = brainstorm_summary

            def render_feedback(entries):
                start = rejection_attempt - len(entries)
                return "\n".join(
                    f"Attempt {start + index}: {entry}"
                    for index, entry in enumerate(entries)
                )

            def build_prompt(entries):
                return build_paper_title_prompt(
                    user_research_prompt=user_research_prompt,
                    topic_prompt=topic_prompt,
                    brainstorm_summary=prompt_brainstorm_summary,
                    existing_papers_from_brainstorm=prompt_existing_papers,
                    reference_papers=reference_papers,
                    rejection_feedback=render_feedback(entries),
                    candidate_titles=candidate_titles,
                )

            fit = fit_prompt_with_feedback(
                feedback_entries,
                build_prompt=build_prompt,
                available_tokens=max_input_tokens,
            )
            prompt = fit.prompt
            retained_feedback = fit.retained_entries

            # Progressive truncation if still too large after shedding rejection feedback
            if count_tokens(prompt) > max_input_tokens:
                logger.warning("PaperTitleSelector: Truncating existing paper outlines/abstracts to fit")
                truncated_existing = []
                for p in existing_papers_from_brainstorm:
                    tp = p.copy()
                    if tp.get("outline"):
                        tp["outline"] = ""
                    if tp.get("abstract") and len(tp["abstract"]) > 200:
                        tp["abstract"] = tp["abstract"][:200] + "..."
                    truncated_existing.append(tp)
                prompt_existing_papers = truncated_existing
                prompt = build_prompt(retained_feedback)
            
            if count_tokens(prompt) > max_input_tokens:
                logger.warning("PaperTitleSelector: Truncating brainstorm summary to fit")
                prompt_brainstorm_summary = (
                    brainstorm_summary[:2000] + "\n... [truncated for context fit]"
                )
                prompt = build_prompt(retained_feedback)
            
            task_id = self.get_current_task_id()
            await api_client_manager.prewarm_assistant_memory_context(
                task_id=task_id,
                role_id=self.role_id,
                prompt=prompt,
            )

            if count_tokens(prompt) > max_input_tokens:
                logger.error("PaperTitleSelector: Cannot fit prompt even after all truncation")
                raise ValueError(
                    "Title generation prompt exceeds context limit even after shedding optional title context."
                )
            from backend.shared.solution_path.integration import with_budgeted_solver_plan
            prompt = with_budgeted_solver_plan(
                prompt,
                getattr(self, "solution_path_manager", None),
                max_input_tokens,
            )

            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Call LLM via api_client_manager (handles boost and fallback)
            logger.info(f"PaperTitleSelector: Generating title with model {self.model_id} (task_id={task_id})")
            
            while True:
                try:
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.model_id,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.max_output_tokens,
                        temperature=0.0,  # Deterministic generation - evolving context provides diversity
                        _moto_context_shed_pending=len(retained_feedback) > 1,
                    )
                    break
                except ProviderContextLengthError:
                    if len(retained_feedback) <= 1:
                        raise
                    retained_feedback = retained_feedback[1:]
                    prompt = build_prompt(retained_feedback)
            
            try:
                return await parse_with_contract_retry(
                    response_text(response),
                    lambda parsed: _parse_title(parsed, role=self.role_id),
                    prompt=prompt,
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_id,
                    context_window=self.context_window,
                    max_output_tokens=self.max_output_tokens,
                    response_noun="paper title selection",
                    response_shape=_TITLE_SHAPE,
                )
            finally:
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)

        except FreeModelExhaustedError:
            raise
        except ModelOutputContractError:
            raise
        except Exception as e:
            if _is_title_model_call_failure(e):
                raise
            logger.error(f"PaperTitleSelector: Error generating title: {e}")
            self._last_generation_error = e
            if self.task_tracking_callback and 'task_id' in dir():
                self.task_tracking_callback("completed", task_id)
            return None
    
    async def _validate_title(
        self,
        user_research_prompt: str,
        topic_prompt: str,
        brainstorm_summary: str,
        existing_papers_from_brainstorm: List[Dict[str, Any]],
        reference_papers: List[Dict[str, Any]],
        proposed_title: str,
        title_reasoning: str
    ) -> Tuple[bool, str]:
        """
        Validate a paper title.
        
        Returns:
            Tuple of (is_valid: bool, rejection_reason: str)

        Raises:
            ModelOutputContractError: the validator reply did not match its JSON
                contract after one bounded retry (not a semantic rejection).
        """
        try:
            # Build validation prompt
            prompt = build_paper_title_validation_prompt(
                user_research_prompt=user_research_prompt,
                topic_prompt=topic_prompt,
                brainstorm_summary=brainstorm_summary,
                existing_papers_from_brainstorm=existing_papers_from_brainstorm,
                reference_papers=reference_papers,
                proposed_title=proposed_title,
                title_reasoning=title_reasoning
            )
            from backend.shared.solution_path.integration import with_validator_hook
            prompt = with_validator_hook(
                prompt, getattr(self, "solution_path_manager", None)
            )

            max_input_tokens = rag_config.get_available_input_tokens(
                self.validator_context_window,
                self.validator_max_output_tokens,
            )
            prompt_tokens = count_tokens(prompt)
            if prompt_tokens > max_input_tokens:
                raise ValueError(
                    "Title validation prompt exceeds the configured validator context window "
                    f"({prompt_tokens} > {max_input_tokens})."
                )
            
            # Generate task ID for validation tracking
            task_id = self.get_current_validation_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Call validator LLM via api_client_manager (handles boost and fallback)
            logger.info(f"PaperTitleSelector: Validating with model {self.validator_model_id} (task_id={task_id})")
            
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=TITLE_VALIDATOR_ROLE_ID,
                model=self.validator_model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.validator_max_output_tokens,
                temperature=0.0  # Deterministic validation - evolving context provides diversity
            )

            try:
                decision, reasoning, data = await parse_with_contract_retry(
                    response_text(response),
                    lambda parsed: _parse_title_validation(parsed, role=TITLE_VALIDATOR_ROLE_ID),
                    prompt=prompt,
                    task_id=task_id,
                    role_id=TITLE_VALIDATOR_ROLE_ID,
                    model=self.validator_model_id,
                    context_window=self.validator_context_window,
                    max_output_tokens=self.validator_max_output_tokens,
                    response_noun="title validation decision",
                    response_shape=_TITLE_VALIDATION_SHAPE,
                )
            except ModelOutputContractError:
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                raise
            from backend.shared.solution_path.integration import enqueue_optional_update
            await enqueue_optional_update(
                data,
                getattr(self, "solution_path_manager", None),
                proposer_role="paper_title_validator",
                source_task_id=task_id,
                source_phase="paper_title_validation",
                source_decision=decision,
            )
            
            # Notify task completed successfully
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            if decision == "accept":
                return True, ""
            else:
                return False, reasoning

        except FreeModelExhaustedError:
            raise
        except ModelOutputContractError:
            raise
        except Exception as e:
            if _is_title_model_call_failure(e):
                raise
            logger.error(f"PaperTitleSelector: Error validating title: {e}")
            if self.task_tracking_callback and 'task_id' in dir():
                self.task_tracking_callback("completed", task_id)
            return False, f"Validation error: {str(e)}"

