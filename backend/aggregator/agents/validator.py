"""
Validator agent - validates submissions sequentially.
Always uses 512-char chunks for consistency.
"""
import asyncio
from typing import Optional, Dict, Callable, List, Any
import logging
import re
import httpx

from backend.shared.config import rag_config
from backend.shared.models import Submission, ValidationResult
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.json_parser import parse_json, sanitize_model_output_for_retry_context
from backend.shared.json_key_recovery import KeySpec, ObjectSchema, recover_key_labels
from backend.shared.model_output_contract import (
    ItemContractProblem,
    ModelOutputContractError,
    report_model_output_normalizations,
)
from backend.shared.utils import count_tokens
from backend.shared.response_extraction import extract_message_text
from backend.shared.solution_path.integration import (
    enqueue_optional_update,
    with_validator_hook,
)
from backend.aggregator.core.context_allocator import ContextAllocationError, context_allocator
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRepairRequiredError,
)
from backend.aggregator.memory.shared_training import shared_training_memory
from backend.aggregator.prompts.validator_prompts import (
    build_validator_prompt,
    build_validator_dual_prompt,
    build_validator_triple_prompt,
    build_cleanup_review_prompt,
    build_removal_validation_prompt,
    get_validator_system_prompt,
    get_validator_json_schema,
    get_validator_dual_system_prompt,
    get_validator_dual_json_schema,
    get_validator_triple_system_prompt,
    get_validator_triple_json_schema,
    get_cleanup_review_system_prompt,
    get_cleanup_review_json_schema,
    get_removal_validation_system_prompt,
    get_removal_validation_json_schema
)
from backend.aggregator.validation.contradiction_checker import contradiction_checker

logger = logging.getLogger(__name__)


VALIDATOR_ROLE_ID = "aggregator_validator"

# One decision object of a dual/triple validator reply, in prompt order. Only the
# free-text fields may be relabeled; identity and decision fields never are.
_BATCH_DECISION_SCHEMA = ObjectSchema(
    name="aggregator_batch_decision",
    keys=(
        KeySpec("submission_number", value_type="int"),
        KeySpec("decision"),
        KeySpec("reasoning", repairable=True),
        KeySpec("summary", repairable=True),
    ),
    item_id_key="submission_number",
)
_BATCH_REPLY_SCHEMA = ObjectSchema(
    name="aggregator_batch_validation",
    keys=(KeySpec("decisions", value_type="list_object", item_schema=_BATCH_DECISION_SCHEMA),),
    allow_extra=frozenset({"solution_path_update"}),
)


class ValidatorOutputContractError(ModelOutputContractError):
    """A validator reply that cannot be used as one decision per submission.

    Raised only after the validator's one bounded repair attempt also failed.
    This is operational, never a decision: no submission is accepted or rejected
    because of it and no submitter receives rejection feedback. The coordinator
    restores the submissions to the front of the queue and validates them one at
    a time. ``stage`` (syntax, shape, missing_key, invalid_value) says which part
    of the contract failed.
    """

    def __init__(self, summary: str, *, batch_size: int = 1, role: str = "", **kwargs: Any) -> None:
        super().__init__(summary, role=role or VALIDATOR_ROLE_ID, **kwargs)
        self.batch_size = batch_size


class BatchValidationInterruptedError(RuntimeError):
    """An internal error stopped a dual/triple validation before any decision.

    Operational but not a model-output contract failure: the model reply was
    never judged. The coordinator restores the batch and validates those
    submissions one at a time. Only the internal exception's type is carried;
    its text (which may name local paths or data) stays in the backend log.
    """

    def __init__(self, *, error_type: str, batch_size: int) -> None:
        super().__init__(f"Batch validation could not complete ({error_type}).")
        self.error_type = error_type
        self.batch_size = batch_size


def _with_batch_size(error: ModelOutputContractError, batch_size: int) -> ValidatorOutputContractError:
    if not isinstance(error, ValidatorOutputContractError):
        raise TypeError("expected a ValidatorOutputContractError")
    error.batch_size = batch_size
    return error


def _decision_problem(
    item: Any,
    *,
    item_path: str,
    expected_number: Optional[int] = None,
) -> Optional[ItemContractProblem]:
    """Return the contract problems of one decision object, or None when valid."""
    if not isinstance(item, dict):
        return ItemContractProblem(item_path=item_path, detail="not a JSON object")
    missing: list[str] = []
    invalid: list[str] = []
    details: list[str] = []
    if expected_number is not None and item.get("submission_number") != expected_number:
        if "submission_number" in item:
            invalid.append("submission_number")
        else:
            missing.append("submission_number")
        details.append(f"expected submission_number {expected_number}")
    if "decision" not in item:
        missing.append("decision")
    elif item.get("decision") not in ("accept", "reject"):
        invalid.append("decision")
        details.append("decision must be accept or reject")
    if "reasoning" not in item:
        missing.append("reasoning")
    elif not isinstance(item.get("reasoning"), str):
        invalid.append("reasoning")
    if "summary" in item and not isinstance(item.get("summary"), str):
        invalid.append("summary")
    if not (missing or invalid or details):
        return None
    number = item.get("submission_number")
    return ItemContractProblem(
        item_path=item_path,
        item_id=str(number) if isinstance(number, int) and expected_number is not None else "",
        missing_keys=tuple(missing),
        invalid_fields=tuple(invalid),
        detail="; ".join(details),
    )


def _problem_stage(problems: List[ItemContractProblem]) -> str:
    if any(problem.invalid_fields for problem in problems):
        return "invalid_value"
    if any(problem.missing_keys for problem in problems):
        return "missing_key"
    return "shape"


def _parse_validator_json(text: str, repairs: list) -> dict:
    """Parse one validator reply into a JSON object or raise a contract error."""
    if not str(text or "").strip():
        raise ValidatorOutputContractError("The validator returned an empty reply", stage="shape")
    try:
        parsed = parse_json(text, repairs=repairs)
    except Exception as exc:
        raise ValidatorOutputContractError.syntax(exc) from exc
    if not isinstance(parsed, dict):
        raise ValidatorOutputContractError("The validator reply was not a JSON object", stage="shape")
    return parsed


def _parse_single_decision(text: str, repairs: list) -> dict:
    """Parse a single-submission validator reply and check its decision contract."""
    parsed = _parse_validator_json(text, repairs)
    problem = _decision_problem(parsed, item_path="")
    if problem is not None:
        summary = "The validator decision did not match the required JSON format"
        if problem.detail:
            summary = f"{summary} ({problem.detail})"
        raise ValidatorOutputContractError(
            summary,
            stage=_problem_stage([problem]),
            missing_keys=problem.missing_keys,
            invalid_fields=problem.invalid_fields,
        )
    return parsed


class ValidatorAgent:
    """
    Validator agent that validates submissions sequentially.
    Always uses constant 512-char chunks.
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
        model_name: str,
        user_prompt: str,
        user_files_content: Dict[str, str],
        websocket_broadcaster: Optional[Callable] = None,
        proof_database_store: Optional[Any] = None,
        solution_path_manager: Optional[Any] = None,
        proof_context_requesting_run_id: str = "",
    ):
        self.model_name = model_name
        self._base_user_prompt = user_prompt
        self._proof_database_store = proof_database_store
        self._proof_context_requesting_run_id = proof_context_requesting_run_id
        self.user_files_content = user_files_content
        self.chunk_size = rag_config.validator_chunk_size  # Always 512
        self.websocket_broadcaster = websocket_broadcaster
        self.solution_path_manager = solution_path_manager
        
        # Control
        self.is_running = False
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "aggregator_validator"
        self.task_tracking_callback: Optional[Callable] = None
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"agg_val_{self.task_sequence:03d}"
    
    async def initialize(self) -> None:
        """Initialize validator agent."""
        logger.info(f"Validator initialized with model {self.model_name}")
    
    async def validate_submission(self, submission: Submission) -> ValidationResult:
        """
        Validate a submission.
        
        Returns:
            ValidationResult with decision and reasoning
        """
        try:
            # Step 1: JSON validation (already done by submitter, but double-check)
            # Step 2: Contradiction check
            contradiction_passed, contradiction_reason = contradiction_checker.check_contradictions(
                submission.content
            )
            
            if not contradiction_passed:
                return ValidationResult(
                    submission_id=submission.submission_id,
                    decision="reject",
                    reasoning=f"Contradiction check failed: {contradiction_reason}",
                    summary=f"Contains contradictions. {contradiction_reason}",
                    contradiction_check_passed=False,
                    json_valid=True
                )
            
            # Step 4: Quality assessment via LLM
            quality_result = await self._assess_quality(submission)
            
            return quality_result
            
        except (
            FreeModelExhaustedError,
            ContextAllocationError,
            RetryableProviderError,
            ProviderRepairRequiredError,
            ValidatorOutputContractError,
        ):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Validation failed: {e}")
            return ValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"Validation error: {e}",
                summary=f"Internal validation error",
                json_valid=False
            )
    
    async def _assess_quality(self, submission: Submission) -> ValidationResult:
        """Assess submission quality using LLM."""
        try:
            # Get context
            shared_training_content = (
                await self.coordinator.get_projected_shared_training_content()
                if getattr(self, "coordinator", None)
                else await shared_training_memory.get_all_content()
            )
            
            # Allocate context
            allocation = await context_allocator.allocate_validator_context(
                user_prompt=self.user_prompt,
                json_schema=self._get_json_schema(),
                system_prompt=self._get_system_prompt(),
                shared_training_content=shared_training_content,
                user_files_content=self.user_files_content,
                submission_content=submission.content,
                chunk_size=self.chunk_size
            )
            
            # Build prompt
            rag_evidence = ""
            if allocation["rag_context"]:
                rag_evidence = allocation["rag_context"].text
            
            prompt = build_validator_prompt(
                self.user_prompt,
                submission.content,
                allocation["direct"],
                rag_evidence
            )
            prompt = with_validator_hook(prompt, self.solution_path_manager)
            
            # CRITICAL: Verify actual prompt size fits in context window
            actual_prompt_tokens = count_tokens(prompt)
            max_allowed_tokens = rag_config.get_available_input_tokens(context_allocator.validator_context_window, rag_config.validator_max_output_tokens)
            configured_context = context_allocator.validator_context_window
            
            if actual_prompt_tokens > max_allowed_tokens:
                raise ContextAllocationError(
                    f"Validator context overflow: assembled prompt requires {actual_prompt_tokens:,} tokens, "
                    f"but the validator can only accept {max_allowed_tokens:,} input tokens "
                    f"(context window: {configured_context:,}, output reserve: {rag_config.validator_max_output_tokens:,}). "
                    "A complete and honest validation requires direct context injection. Please condense into a new prompt "
                    "and restart, or select a validator model with a larger context window.",
                    required_tokens=actual_prompt_tokens,
                    available_tokens=max_allowed_tokens,
                    context_window=configured_context,
                    output_reserve=rag_config.validator_max_output_tokens,
                )
            
            logger.debug(
                f"Validator prompt: {actual_prompt_tokens} tokens (max: {max_allowed_tokens}, "
                f"configured: {configured_context})"
            )
            
            # Log RAG usage for transparency
            if allocation.get("rag_context") and allocation["rag_context"].text:
                logger.info(
                    f"Validator using RAG context: {len(allocation['rag_context'].evidence)} evidence chunks, "
                    f"{allocation['rag_context'].metadata.get('token_count', 0)} tokens, "
                    f"coverage={allocation['rag_context'].coverage:.2f}"
                )
            else:
                logger.debug("Validator: All content direct-injected, no RAG context used")
            
            # Generate task ID for tracking
            task_id = self.get_current_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Generate validation with retry for 400 errors
            response = None
            call_metadata = {}
            max_retries = 3  # 400 errors won't fix themselves - fail fast
            
            for attempt in range(max_retries):
                try:
                    # Use api_client_manager for boost support
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=rag_config.validator_max_output_tokens  # User-configurable max output tokens
                    )
                    call_metadata = api_client_manager.extract_call_metadata(response)
                    break  # Success
                    
                except ProviderContextLengthError as e:
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    raise ContextAllocationError.from_provider_error(
                        e,
                        "Validator context overflow or provider context mismatch: the assembled prompt "
                        f"requires {actual_prompt_tokens:,} tokens and the configured validator input budget "
                        f"is {max_allowed_tokens:,} tokens (context window: {configured_context:,}, "
                        f"output reserve: {rag_config.validator_max_output_tokens:,}). The provider rejected "
                        "the request as too large. A complete and honest validation requires direct context "
                        "injection. Please condense into a new prompt and restart, select a validator model "
                        "with a larger context window, or reload the local model with the configured context window.",
                        required_tokens=actual_prompt_tokens,
                        available_tokens=max_allowed_tokens,
                        context_window=configured_context,
                        output_reserve=rag_config.validator_max_output_tokens,
                    ) from e
                except (httpx.HTTPStatusError, ValueError) as e:
                    if api_client_manager.is_provider_failure(e):
                        raise
                    error_msg = str(e)
                    is_400_or_context = "400" in error_msg or "context" in error_msg.lower()
                    
                    # Detect LM Studio context overflow
                    if "context" in error_msg.lower() and "overflow" in error_msg.lower():
                        logger.critical(
                            f"⚠️  LM STUDIO CONTEXT MISMATCH DETECTED ⚠️\n"
                            f"LM Studio reported context overflow: {error_msg}\n"
                            f"Configured validator context: {configured_context} tokens\n"
                            f"Assembled prompt size: {actual_prompt_tokens} tokens\n\n"
                            f"DIAGNOSIS: LM Studio loaded the model with a SMALLER context than configured.\n"
                            f"SOLUTION: \n"
                            f"  1. Stop the aggregator\n"
                            f"  2. In LM Studio: Unload the validator model\n"
                            f"  3. In LM Studio: Reload with context={configured_context}\n"
                            f"  4. Restart the aggregator\n"
                        )
                    
                    if is_400_or_context and attempt < max_retries - 1:
                        backoff_time = min(2 ** attempt, 16)
                        logger.warning(
                            f"Validator: HTTP error (attempt {attempt + 1}/{max_retries}): {error_msg}. "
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
                            error=e,
                        )
                        continue
                    else:
                        logger.error(f"Validator: Failed to generate validation after {attempt + 1} attempts: {e}")
                        
                        if "context" in error_msg.lower():
                            raise ContextAllocationError(
                                f"Validator context overflow or provider context mismatch: the assembled prompt "
                                f"requires {actual_prompt_tokens:,} tokens and the configured validator input budget "
                                f"is {max_allowed_tokens:,} tokens (context window: {configured_context:,}, "
                                f"output reserve: {rag_config.validator_max_output_tokens:,}). The provider still rejected "
                                "the request as too large, so the loaded/provider context is smaller than configured. "
                                "A complete and honest validation requires direct context injection. Please condense into "
                                "a new prompt and restart, select a validator model with a larger context window, or reload "
                                "the local model with the configured context window.",
                                required_tokens=actual_prompt_tokens,
                                available_tokens=max_allowed_tokens,
                                context_window=configured_context,
                                output_reserve=rag_config.validator_max_output_tokens,
                            ) from e
                        
                        # Notify task completed (failed but still completed)
                        if self.task_tracking_callback:
                            self.task_tracking_callback("completed", task_id)
                        
                        return ValidationResult(
                            submission_id=submission.submission_id,
                            decision="reject",
                            reasoning=f"Quality assessment error: {e}",
                            summary="Internal error",
                            json_valid=False
                        )
                        
                except ProviderContextLengthError as e:
                    raise ContextAllocationError.from_provider_error(
                        e,
                        "Validator context overflow or provider context mismatch during JSON retry: "
                        "the provider rejected the mandatory validation prompt as too large.",
                        context_window=context_allocator.validator_context_window,
                        output_reserve=rag_config.validator_max_output_tokens,
                    ) from e
                except RetryableProviderError:
                    raise
                except ProviderRepairRequiredError:
                    raise
                except Exception as e:
                    if api_client_manager.is_provider_failure(e):
                        raise
                    logger.error(f"Validator: Unexpected error during validation: {e}")
                    # Notify task completed (failed but still completed)
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    return ValidationResult(
                        submission_id=submission.submission_id,
                        decision="reject",
                        reasoning=f"Quality assessment error: {e}",
                        summary="Internal error",
                        json_valid=False
                    )
            
            # Some reasoning models (e.g., DeepSeek R1, certain GPT variants) output
            # JSON in the 'reasoning' field, which extract_message_text covers.
            llm_output = ""
            if response and response.get("choices"):
                llm_output = extract_message_text(response["choices"][0].get("message") or {})

                # Cache model config on first successful API call (only relevant for LM Studio)
                try:
                    await lm_studio_client.cache_model_load_config(self.model_name, {
                        "context_length": context_allocator.validator_context_window,
                        "model_path": self.model_name
                    })
                except Exception as exc:
                    # Only applies to LM Studio models; cache misses should not fail validation.
                    logger.debug("Validator skipped LM Studio cache warmup: %s", exc)

            # A reply that breaks the decision contract is operational, never a
            # decision: one bounded repair, then the coordinator requeues it.
            repairs: list = []
            try:
                parsed = _parse_single_decision(llm_output, repairs)
            except ValidatorOutputContractError as first_error:
                logger.info(
                    "Validator: reply broke the decision contract (%s); attempting one repair",
                    first_error.stage,
                )
                retry_output, retry_call_metadata = await self._request_contract_retry(
                    prompt,
                    llm_output,
                    self._single_retry_prompt(first_error),
                    f"{task_id}_retry",
                )
                if retry_call_metadata:
                    call_metadata = retry_call_metadata
                repairs = []
                try:
                    parsed = _parse_single_decision(retry_output, repairs)
                except ValidatorOutputContractError:
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    raise
                logger.info("Validator: Contract repair succeeded")
            await report_model_output_normalizations(self.role_id, repairs, task_id=task_id)

            # Notify task completed successfully
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            decision = parsed["decision"]
            await enqueue_optional_update(
                parsed,
                self.solution_path_manager,
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="submission_validation",
                source_decision=decision,
            )
            reasoning = parsed["reasoning"]
            summary = parsed.get("summary", "").strip()

            # For rejections, if summary is missing/empty, use reasoning as fallback
            if decision == "reject" and not summary:
                summary = reasoning[:750]
                logger.debug(f"Validator: No summary provided for rejection, using reasoning as fallback")

            return ValidationResult(
                submission_id=submission.submission_id,
                decision=decision,
                reasoning=reasoning,
                summary=summary,
                contradiction_check_passed=True,
                json_valid=True,
                metadata={"llm_call": call_metadata}
            )

        except ProviderContextLengthError as e:
            raise ContextAllocationError.from_provider_error(
                e,
                "Validator context overflow or provider context mismatch: the provider rejected "
                "the mandatory validation prompt as too large.",
                context_window=context_allocator.validator_context_window,
                output_reserve=rag_config.validator_max_output_tokens,
            ) from e
        except (ContextAllocationError, ValidatorOutputContractError):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Quality assessment failed: {e}")
            return ValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"Quality assessment error: {e}",
                summary="Internal error",
                json_valid=False
            )
    
    # =========================================================================
    # BATCH VALIDATION METHODS
    # =========================================================================
    
    async def validate_batch(self, submissions: List[Submission]) -> List[ValidationResult]:
        """
        Validate 1-3 submissions at once using batch-specific prompts.
        
        - 1 submission: uses existing single prompt
        - 2 submissions: uses dual prompt (independent assessment + redundancy check)
        - 3 submissions: uses triple prompt (independent assessment + redundancy check)
        
        Each submission is first checked individually for contradiction issues.
        Then all are evaluated together for quality and intra-batch redundancy.
        
        Args:
            submissions: List of 1-3 submissions to validate
            
        Returns:
            List of ValidationResult in same order as input submissions
        """
        if not submissions:
            return []
        
        # For single submission, use existing method
        if len(submissions) == 1:
            result = await self.validate_submission(submissions[0])
            return [result]
        
        logger.info(f"Batch validation: Processing {len(submissions)} submissions")
        
        # Pre-checks for each submission (contradiction check)
        pre_check_results = []
        valid_submissions = []
        valid_indices = []
        
        for i, submission in enumerate(submissions):
            pre_check_result = await self._run_pre_checks(submission)
            if pre_check_result is not None:
                # Pre-check failed - add to results directly
                pre_check_results.append((i, pre_check_result))
                logger.info(f"Batch validation: Submission {i+1} failed pre-check")
            else:
                # Pre-check passed - will be evaluated by LLM
                valid_submissions.append(submission)
                valid_indices.append(i)
        
        # If all submissions failed pre-checks, return those results
        if not valid_submissions:
            results = [None] * len(submissions)
            for i, result in pre_check_results:
                results[i] = result
            return results
        
        # Quality assessment via LLM for submissions that passed pre-checks
        llm_results = await self._assess_batch_quality(valid_submissions)
        
        # Combine pre-check failures and LLM results in original order
        results = [None] * len(submissions)
        for i, result in pre_check_results:
            results[i] = result
        for idx, llm_idx in enumerate(valid_indices):
            results[llm_idx] = llm_results[idx]
        
        return results
    
    async def _run_pre_checks(self, submission: Submission) -> Optional[ValidationResult]:
        """
        Run contradiction pre-check on a submission.
        
        Returns:
            ValidationResult if pre-check failed, None if passed
        """
        # Contradiction check
        contradiction_passed, contradiction_reason = contradiction_checker.check_contradictions(
            submission.content
        )
        if not contradiction_passed:
            return ValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"Contradiction check failed: {contradiction_reason}",
                summary=f"Contains contradictions. {contradiction_reason}",
                contradiction_check_passed=False,
                json_valid=True
            )
        
        return None  # Pre-checks passed
    
    async def _assess_batch_quality(self, submissions: List[Submission]) -> List[ValidationResult]:
        """
        Assess quality of multiple submissions using batch prompts.
        
        Args:
            submissions: List of 2-3 submissions that passed pre-checks
            
        Returns:
            List of ValidationResult in same order
        """
        try:
            batch_size = len(submissions)
            logger.info(f"Batch quality assessment: {batch_size} submissions")
            
            # If only 1 submission remains after pre-checks, use single submission path
            if batch_size == 1:
                result = await self._assess_quality(submissions[0])
                return [result]
            
            # Get appropriate prompts based on batch size
            if batch_size == 2:
                system_prompt = get_validator_dual_system_prompt()
                json_schema = get_validator_dual_json_schema()
                build_prompt = build_validator_dual_prompt
            else:  # batch_size == 3
                system_prompt = get_validator_triple_system_prompt()
                json_schema = get_validator_triple_json_schema()
                build_prompt = build_validator_triple_prompt
            
            # Get context
            shared_training_content = (
                await self.coordinator.get_projected_shared_training_content()
                if getattr(self, "coordinator", None)
                else await shared_training_memory.get_all_content()
            )
            
            # CRITICAL FIX: Properly account for batch-specific overhead
            # The context allocator expects single submission format, but batch prompts have:
            # - "SUBMISSION 1 TO VALIDATE:\n", "SUBMISSION 2 TO VALIDATE:\n", etc.
            # - Extra separators between submissions
            # Build batch-formatted content that matches actual prompt structure so token counting is accurate
            
            # Actual prompt format: "SUBMISSION 1 TO VALIDATE:\ncontent1\n---\nSUBMISSION 2 TO VALIDATE:\ncontent2"
            batch_formatted_parts = []
            for i, s in enumerate(submissions, 1):
                batch_formatted_parts.append(f"SUBMISSION {i} TO VALIDATE:\n{s.content}")
            batch_formatted_content = "\n---\n".join(batch_formatted_parts)
            
            allocation = await context_allocator.allocate_validator_context(
                user_prompt=self.user_prompt,
                json_schema=json_schema,
                system_prompt=system_prompt,
                shared_training_content=shared_training_content,
                user_files_content=self.user_files_content,
                submission_content=batch_formatted_content,
                chunk_size=self.chunk_size
            )
            
            # Build prompt
            rag_evidence = ""
            if allocation["rag_context"]:
                rag_evidence = allocation["rag_context"].text
            
            submission_contents = [s.content for s in submissions]
            prompt = build_prompt(
                self.user_prompt,
                submission_contents,
                allocation["direct"],
                rag_evidence
            )
            prompt = with_validator_hook(
                prompt, self.solution_path_manager, batch=True
            )
            # A dual/triple response may originate at most one update for the
            # batch as a whole, never one competing update per decision.
            
            # Verify prompt size
            actual_prompt_tokens = count_tokens(prompt)
            max_allowed_tokens = rag_config.get_available_input_tokens(context_allocator.validator_context_window, rag_config.validator_max_output_tokens)
            
            if actual_prompt_tokens > max_allowed_tokens:
                raise ContextAllocationError(
                    f"Validator context overflow: batch validation prompt requires {actual_prompt_tokens:,} tokens, "
                    f"but the validator can only accept {max_allowed_tokens:,} input tokens "
                    f"(context window: {context_allocator.validator_context_window:,}, "
                    f"output reserve: {rag_config.validator_max_output_tokens:,}). A complete and honest batch validation "
                    "requires direct context injection. Please condense into a new prompt and restart, or select a "
                    "validator model with a larger context window.",
                    required_tokens=actual_prompt_tokens,
                    available_tokens=max_allowed_tokens,
                    context_window=context_allocator.validator_context_window,
                    output_reserve=rag_config.validator_max_output_tokens,
                )
            
            logger.debug(f"Batch validator prompt: {actual_prompt_tokens} tokens (max: {max_allowed_tokens})")
            
            # Generate task ID for tracking
            task_id = self.get_current_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Generate validation using api_client_manager for boost support
            call_metadata = {}
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=self.role_id,
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=rag_config.validator_max_output_tokens
            )
            call_metadata = api_client_manager.extract_call_metadata(response)
            
            def parse_batch(text: str, repairs: list) -> dict:
                """Parse a dual/triple reply; raise unless it holds exactly one
                well-formed, correctly numbered decision per submission."""
                try:
                    parsed = _parse_validator_json(text, repairs)
                except ValidatorOutputContractError as error:
                    raise _with_batch_size(error, batch_size)
                parsed, key_repairs = recover_key_labels(parsed, _BATCH_REPLY_SCHEMA)
                repairs.extend(key_repairs)
                decisions = parsed.get("decisions")
                if not isinstance(decisions, list):
                    raise _with_batch_size(
                        ValidatorOutputContractError(
                            f"Expected a 'decisions' list with {batch_size} decisions for this batch",
                            stage="missing_key" if "decisions" not in parsed else "shape",
                        ),
                        batch_size,
                    )
                if len(decisions) != batch_size:
                    raise _with_batch_size(
                        ValidatorOutputContractError(
                            f"Expected {batch_size} decisions for this batch, got {len(decisions)}",
                        ),
                        batch_size,
                    )
                problems = [
                    problem
                    for problem in (
                        _decision_problem(
                            item,
                            item_path=f"decisions[{index}]",
                            expected_number=index + 1,  # submission_number is 1-indexed
                        )
                        for index, item in enumerate(decisions)
                    )
                    if problem is not None
                ]
                if problems:
                    raise _with_batch_size(
                        ValidatorOutputContractError.from_item_problems(
                            item_noun_plural="batch decisions",
                            total=batch_size,
                            problems=problems,
                            stage=_problem_stage(problems),
                        ),
                        batch_size,
                    )
                return parsed

            llm_output = ""
            if response and response.get("choices"):
                llm_output = extract_message_text(response["choices"][0].get("message") or {})

            repairs: list = []
            try:
                parsed = parse_batch(llm_output, repairs)
            except ValidatorOutputContractError as first_error:
                logger.warning(
                    "Batch validator: reply broke the batch contract (%s); attempting one repair",
                    first_error.stage,
                )
                retry_output, retry_call_metadata = await self._request_contract_retry(
                    prompt,
                    llm_output,
                    self._batch_retry_prompt(batch_size, first_error),
                    f"{task_id}_batch_retry",
                )
                if retry_call_metadata:
                    call_metadata = retry_call_metadata
                repairs = []
                try:
                    parsed = parse_batch(retry_output, repairs)
                except ValidatorOutputContractError as final_error:
                    logger.error("Batch validator: %s", final_error)
                    if self.task_tracking_callback:
                        self.task_tracking_callback("completed", task_id)
                    raise
                logger.info("Batch validator: Contract repair succeeded")
            await report_model_output_normalizations(self.role_id, repairs, task_id=task_id)
            decisions_list = parsed["decisions"]

            # Create validation results using verified order
            results = []
            for i, submission in enumerate(submissions):
                decision_data = decisions_list[i]

                # Extract summary with fallback for rejections
                decision = decision_data["decision"]
                reasoning = decision_data.get("reasoning", "")
                summary = decision_data.get("summary", "").strip()
                
                # For rejections, if summary is missing/empty, use reasoning as fallback
                if decision == "reject" and not summary:
                    summary = reasoning[:750]
                    logger.debug(f"Batch validator: No summary provided for rejection {i+1}, using reasoning as fallback")
                
                results.append(ValidationResult(
                    submission_id=submission.submission_id,
                    decision=decision,
                    reasoning=reasoning,
                    summary=summary,
                    contradiction_check_passed=True,
                    json_valid=True,
                    metadata={"llm_call": call_metadata}
                ))

            batch_decisions = {result.decision for result in results}
            source_decision = (
                next(iter(batch_decisions))
                if len(batch_decisions) == 1
                else "mixed"
            )
            await enqueue_optional_update(
                parsed,
                self.solution_path_manager,
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="batch_submission_validation",
                source_decision=source_decision,
            )
            
            # Notify task completed successfully
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            # Log batch results
            accept_count = sum(1 for r in results if r.decision == "accept")
            logger.info(f"Batch validation complete: {accept_count}/{batch_size} accepted")
            
            return results
            
        except ProviderContextLengthError as e:
            raise ContextAllocationError.from_provider_error(
                e,
                "Validator context overflow or provider context mismatch during batch validation: "
                "the provider rejected the mandatory validation prompt as too large.",
                required_tokens=locals().get("actual_prompt_tokens"),
                available_tokens=locals().get("max_allowed_tokens"),
                context_window=context_allocator.validator_context_window,
                output_reserve=rag_config.validator_max_output_tokens,
            ) from e
        except (
            FreeModelExhaustedError,
            ContextAllocationError,
            RetryableProviderError,
            ProviderRepairRequiredError,
            ValidatorOutputContractError,
        ):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            error_text = str(e)
            if "context" in error_text.lower():
                raise ContextAllocationError(
                    f"Validator context overflow or provider context mismatch during batch validation: "
                    f"the validator prompt could not be submitted with the configured context window "
                    f"({context_allocator.validator_context_window:,}) and output reserve "
                    f"({rag_config.validator_max_output_tokens:,}). A complete and honest batch validation "
                    "requires direct context injection. Please condense into a new prompt and restart, "
                    "select a validator model with a larger context window, or reload the local model with "
                    "the configured context window.",
                    context_window=context_allocator.validator_context_window,
                    output_reserve=rag_config.validator_max_output_tokens,
                ) from e
            logger.error(f"Batch quality assessment failed: {e}", exc_info=True)
            raise BatchValidationInterruptedError(
                error_type=type(e).__name__,
                batch_size=len(submissions),
            ) from e
    
    @staticmethod
    def _single_retry_prompt(error: ValidatorOutputContractError) -> str:
        """Repair instruction for a single-submission reply that broke its contract."""
        if error.stage == "syntax":
            header = (
                "Your previous response could not be parsed as valid JSON.\n\n"
                f"PARSE ERROR: {error}\n\n"
            )
        else:
            header = (
                "Your previous response did not match the required JSON format.\n\n"
                f"CONTRACT ERROR: {error}\n\n"
            )
        return header + (
            "Please provide the same validation decision in valid JSON format:\n"
            "{\n"
            '  "decision": "accept" or "reject",\n'
            '  "reasoning": "your reasoning here",\n'
            '  "summary": "brief summary here"\n'
            "}\n\n"
            "Retain the one valid optional top-level `solution_path_update` "
            "from your previous response if present; omission remains valid.\n"
            "CRITICAL: Properly escape all backslashes (use \\\\) and quotes (use \\\").\n"
            "Respond with ONLY the JSON object, no markdown, no explanation."
        )

    @staticmethod
    def _batch_retry_prompt(batch_size: int, error: ValidatorOutputContractError) -> str:
        """Repair instruction for a dual/triple reply that broke its contract."""
        if batch_size == 2:
            example_format = '''
{
  "decisions": [
    {"submission_number": 1, "decision": "accept", "reasoning": "...", "summary": ""},
    {"submission_number": 2, "decision": "reject", "reasoning": "...", "summary": "..."}
  ]
}'''
        else:
            example_format = '''
{
  "decisions": [
    {"submission_number": 1, "decision": "accept", "reasoning": "...", "summary": ""},
    {"submission_number": 2, "decision": "reject", "reasoning": "...", "summary": "..."},
    {"submission_number": 3, "decision": "accept", "reasoning": "...", "summary": ""}
  ]
}'''

        if error.stage == "syntax":
            header = "Your previous response could not be parsed as valid JSON.\n\n"
        else:
            header = (
                "Your previous response did not match the required JSON format.\n\n"
                f"CONTRACT ERROR: {error}\n\n"
            )
        return header + (
            f"Please provide the same validation decisions in valid JSON format:{example_format}\n\n"
            "The object may also retain the one valid optional top-level "
            "`solution_path_update` from your previous response beside `decisions`; "
            "never place it inside an individual decision. Omission remains valid.\n"
            "CRITICAL: Properly escape all backslashes (use \\\\) and quotes (use \\\").\n"
            "Respond with ONLY the JSON object, no markdown, no explanation."
        )

    async def _request_contract_retry(
        self,
        original_prompt: str,
        failed_output: str,
        retry_prompt: str,
        retry_task_id: str,
    ) -> tuple[str, Dict[str, Any]]:
        """Ask the validator once to repair a reply that broke its JSON contract.

        Returns the repaired reply text ("" when the request produced none) and
        its call metadata. Provider failures propagate to the shared provider
        recovery path; they are never treated as a contract failure.
        """
        try:
            # Keep conversational retry context, but never replay private
            # model thought/channel/control tokens as an assistant turn.
            failed_output_preview = sanitize_model_output_for_retry_context(
                failed_output,
                max_chars=2000,  # ~500 tokens - enough for error context
            )
            conversation_tokens = (
                count_tokens(original_prompt)
                + count_tokens(failed_output_preview)
                + count_tokens(retry_prompt)
            )
            max_input = rag_config.get_available_input_tokens(
                context_allocator.validator_context_window,
                rag_config.validator_max_output_tokens,
            )
            if failed_output_preview and conversation_tokens <= max_input:
                messages = [
                    {"role": "user", "content": original_prompt},
                    {"role": "assistant", "content": failed_output_preview},
                    {"role": "user", "content": retry_prompt},
                ]
            else:
                # Too large (or no prior reply to replay): retry with the original prompt
                logger.warning(
                    "Validator: repair conversation does not fit (%s > %s) or has no prior "
                    "reply; retrying with the original prompt only",
                    conversation_tokens,
                    max_input,
                )
                messages = [{"role": "user", "content": original_prompt}]
            retry_response = await api_client_manager.generate_completion(
                task_id=retry_task_id,
                role_id=self.role_id,
                model=self.model_name,
                messages=messages,
                max_tokens=rag_config.validator_max_output_tokens,
            )
        except ProviderContextLengthError as e:
            raise ContextAllocationError.from_provider_error(
                e,
                "Validator context overflow or provider context mismatch during JSON retry: "
                "the provider rejected the mandatory validation prompt as too large.",
                context_window=context_allocator.validator_context_window,
                output_reserve=rag_config.validator_max_output_tokens,
            ) from e
        except (RetryableProviderError, ProviderRepairRequiredError, FreeModelExhaustedError):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.warning("Validator: repair request failed - %s", e)
            return "", {}
        if not retry_response or not retry_response.get("choices"):
            logger.warning("Validator: repair request returned no choices")
            return "", {}
        call_metadata = api_client_manager.extract_call_metadata(retry_response)
        message = retry_response["choices"][0].get("message") or {}
        return extract_message_text(message), call_metadata

    async def _retry_validator_json_parse(
        self,
        original_prompt: str,
        failed_output: str,
        task_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Run one bounded repair while preserving an optional path proposal."""
        safe = sanitize_model_output_for_retry_context(
            failed_output, max_chars=2000
        )
        repair = (
            "Your previous validator response was invalid JSON. Return the exact "
            "same primary decision as one corrected JSON object. Retain the one "
            "valid optional top-level `solution_path_update` if present; omission "
            "remains valid. Return JSON only."
        )
        messages = [
            {"role": "user", "content": original_prompt},
            {"role": "assistant", "content": safe},
            {"role": "user", "content": repair},
        ]
        max_input = rag_config.get_available_input_tokens(
            context_allocator.validator_context_window,
            rag_config.validator_max_output_tokens,
        )
        if sum(count_tokens(item["content"]) for item in messages) > max_input:
            messages = [
                {"role": "user", "content": original_prompt},
                {"role": "user", "content": repair},
            ]
        response = await api_client_manager.generate_completion(
            task_id=f"{task_id}_json_retry",
            role_id=self.role_id,
            model=self.model_name,
            messages=messages,
            max_tokens=rag_config.validator_max_output_tokens,
        )
        if not response.get("choices"):
            return None
        message = response["choices"][0].get("message", {})
        repaired = parse_json(extract_message_text(message))
        return repaired if isinstance(repaired, dict) else None
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for single submission."""
        return get_validator_system_prompt()
    
    def _get_json_schema(self) -> str:
        """Get JSON schema for single submission."""
        return get_validator_json_schema()
    
    # =========================================================================
    # CLEANUP REVIEW METHODS
    # =========================================================================

    async def _cleanup_submissions_context(self) -> str:
        """Formatted accepted submissions as the model may see them.

        Uses the coordinator's owning-run projection (pruned linked inline
        proofs and the proof appendix left out) while keeping each remaining
        submission's canonical number, so a proposed removal targets the same
        canonical entry the cleanup later removes.
        """
        coordinator = getattr(self, "coordinator", None)
        if coordinator is not None:
            return await coordinator.get_projected_shared_training_content(formatted=True)
        return await shared_training_memory.get_all_content_formatted(strip_proofs=True)

    @staticmethod
    def _visible_submission_numbers(formatted_submissions: str) -> set[int]:
        """Canonical submission numbers present in a formatted projection."""
        return {
            int(number)
            for number in re.findall(
                r"^SUBMISSION #(\d+) \| Accepted:",
                formatted_submissions,
                flags=re.MULTILINE,
            )
        }

    async def perform_cleanup_review(self) -> Optional[Dict]:
        """
        Perform a cleanup review of the accepted submissions database.
        
        Reviews all accepted submissions and identifies if any ONE submission
        should be removed due to redundancy, contradictions, or other issues.
        
        CRITICAL: This method NEVER skips due to prompt size. If submissions are
        too large for direct injection, it uses RAG to retrieve relevant context.
        
        Returns:
            Dict with {"submission_number": int, "reasoning": str} if removal proposed,
            None if no removal needed
        """
        try:
            logger.info("=" * 60)
            logger.info("CLEANUP DEBUG: ========== PHASE 1: CLEANUP REVIEW START ==========")
            logger.info("=" * 60)
            
            # Get all submissions formatted, as the model may see them
            all_submissions = await self._cleanup_submissions_context()
            submission_count = await shared_training_memory.get_insights_count()
            
            logger.info(f"CLEANUP DEBUG: Database has {submission_count} submissions")
            logger.info(f"CLEANUP DEBUG: Formatted submissions length: {len(all_submissions)} chars")
            
            if not all_submissions.strip():
                logger.info("CLEANUP DEBUG: No submissions in database, skipping cleanup review")
                logger.info("Cleanup review: No submissions in database, skipping")
                return None
            
            # Log a preview of the formatted submissions (first 1000 chars)
            logger.debug(f"CLEANUP DEBUG: Formatted submissions preview:\n{all_submissions[:1000]}...")
            
            # Use context allocator to handle large databases via RAG
            # CRITICAL: This NEVER skips - it uses RAG when content is too large
            context_result = await context_allocator.allocate_cleanup_review_context(
                user_prompt=self.user_prompt,
                json_schema=get_cleanup_review_json_schema(),
                system_prompt=get_cleanup_review_system_prompt(),
                all_submissions_formatted=all_submissions,
                user_files_content=self.user_files_content or {}
            )
            
            rag_context = context_result["rag_context"]
            submissions_ragged = context_result["submissions_ragged"]
            user_files_ragged = context_result.get("user_files_ragged", False)
            
            if submissions_ragged:
                logger.info(
                    f"CLEANUP DEBUG: Submissions too large for direct injection - using RAG retrieval. "
                    f"RAG evidence available: {rag_context is not None and rag_context.text}"
                )
            else:
                logger.info("CLEANUP DEBUG: All submissions fit in direct injection")
            
            # Build user files context if not using RAG
            user_files_context = ""
            if not user_files_ragged and self.user_files_content:
                user_files_context = "\n\n".join([
                    f"--- {name} ---\n{content}"
                    for name, content in self.user_files_content.items()
                ])
                logger.info(f"CLEANUP DEBUG: User files context length: {len(user_files_context)} chars")
            
            # Build the cleanup review prompt
            # If submissions were RAGed, we pass empty string for all_submissions and use rag_evidence
            if submissions_ragged:
                # Get RAG evidence text
                rag_evidence = rag_context.text if rag_context and rag_context.text else ""
                
                # Build prompt with RAG evidence instead of all submissions
                prompt = build_cleanup_review_prompt(
                    user_prompt=self.user_prompt,
                    all_submissions_formatted="[Database too large for direct injection - see retrieved evidence below]",
                    context=user_files_context,
                    rag_evidence=rag_evidence
                )
                logger.info(f"CLEANUP DEBUG: Built cleanup review prompt WITH RAG evidence, length: {len(prompt)} chars")
            else:
                # Direct injection - all submissions fit
                prompt = build_cleanup_review_prompt(
                    user_prompt=self.user_prompt,
                    all_submissions_formatted=all_submissions,
                    context=user_files_context
                )
                logger.info(f"CLEANUP DEBUG: Built cleanup review prompt with direct injection, length: {len(prompt)} chars")
            prompt = with_validator_hook(prompt, self.solution_path_manager)
            
            # Verify prompt size (should now always fit due to RAG handling)
            from backend.shared.utils import count_tokens
            actual_prompt_tokens = count_tokens(prompt)
            max_allowed_tokens = rag_config.get_available_input_tokens(context_allocator.validator_context_window, rag_config.validator_max_output_tokens)
            
            logger.info(f"CLEANUP DEBUG: Final prompt tokens: {actual_prompt_tokens}, Max allowed: {max_allowed_tokens}")
            logger.info(f"CLEANUP DEBUG: Context window: {context_allocator.validator_context_window}")
            
            # This should no longer happen due to RAG handling, but log if it does
            if actual_prompt_tokens > max_allowed_tokens:
                logger.error(
                    f"CLEANUP DEBUG: UNEXPECTED - Prompt still too large after RAG ({actual_prompt_tokens} > {max_allowed_tokens}). "
                    f"This indicates a bug in context allocation. Proceeding anyway."
                )
            
            logger.info(f"CLEANUP DEBUG: Prompt size OK, sending to LLM model: {self.model_name}")
            logger.info(f"Cleanup review: Analyzing {submission_count} submissions")
            
            # Generate task ID for tracking and boost support
            task_id = self.get_current_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Generate cleanup review using api_client_manager for boost support
            logger.info(f"CLEANUP DEBUG: Calling LLM with max_tokens={rag_config.validator_max_output_tokens}, task_id={task_id}")
            try:
                response = await api_client_manager.generate_completion(
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=rag_config.validator_max_output_tokens
                )
            except ProviderContextLengthError as api_error:
                raise ContextAllocationError.from_provider_error(
                    api_error,
                    "Validator context overflow or provider context mismatch during cleanup review: "
                    "the provider rejected the mandatory cleanup prompt as too large.",
                    required_tokens=actual_prompt_tokens,
                    available_tokens=max_allowed_tokens,
                    context_window=context_allocator.validator_context_window,
                    output_reserve=rag_config.validator_max_output_tokens,
                ) from api_error
            except Exception as api_error:
                logger.error(f"CLEANUP DEBUG: API call failed: {api_error}")
                # Notify task completed even on failure
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                raise
            
            # Notify task completed (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            logger.info(f"CLEANUP DEBUG: LLM response received: {response is not None}")
            
            if not response or not response.get("choices"):
                logger.error("CLEANUP DEBUG: NO RESPONSE FROM LLM - response is None or has no choices")
                logger.error(f"CLEANUP DEBUG: Raw response object: {response}")
                logger.error("Cleanup review: No response from LLM")
                return None
            
            logger.info(f"CLEANUP DEBUG: Response has {len(response.get('choices', []))} choices")
            
            # Extract content from either 'content' or 'reasoning' field
            message = response["choices"][0]["message"]
            llm_output = extract_message_text(message)
            
            logger.info(f"CLEANUP DEBUG: LLM output length: {len(llm_output)} chars")
            logger.info(f"CLEANUP DEBUG: Raw LLM output (first 1000 chars):\n{llm_output[:1000]}")
            if len(llm_output) > 1000:
                logger.debug(f"CLEANUP DEBUG: Full LLM output:\n{llm_output}")
            
            # Parse JSON
            try:
                logger.info("CLEANUP DEBUG: Attempting to parse JSON from LLM output...")
                parsed = parse_json(llm_output)
                logger.info(f"CLEANUP DEBUG: JSON parsed successfully: {parsed}")
            except Exception as e:
                logger.warning(f"CLEANUP DEBUG: JSON PARSE FAILED: {e}")
                logger.warning(f"CLEANUP DEBUG: Raw output that failed to parse:\n{llm_output}")
                logger.warning(f"Cleanup review: JSON parse failed: {e}")
                parsed = await self._retry_validator_json_parse(
                    prompt, llm_output, task_id
                )
                if parsed is None:
                    return None
            # Check if removal is recommended
            should_remove = parsed.get("should_remove", False)
            submission_number = parsed.get("submission_number")
            reasoning = parsed.get("reasoning", "")
            
            logger.info(f"CLEANUP DEBUG: Parsed fields - should_remove={should_remove}, submission_number={submission_number}")
            logger.info(f"CLEANUP DEBUG: Reasoning (first 300 chars): {reasoning[:300]}")
            
            if not should_remove:
                logger.info(f"CLEANUP DEBUG: NO REMOVAL NEEDED - should_remove is False")
                logger.info(f"Cleanup review: No removal needed - {reasoning[:200]}")
                return None
            
            if submission_number is None:
                logger.warning("CLEANUP DEBUG: INVALID RESPONSE - should_remove=true but no submission_number provided")
                logger.warning("Cleanup review: should_remove=true but no submission_number provided")
                return None

            if submission_number not in self._visible_submission_numbers(all_submissions):
                logger.warning(
                    f"Cleanup review: proposed submission #{submission_number} is not in the "
                    "model-visible accepted memory for this run; keeping all submissions"
                )
                return None

            await enqueue_optional_update(
                parsed,
                self.solution_path_manager,
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="cleanup_review_validation",
                source_decision="accept",
            )
            
            logger.info(f"CLEANUP DEBUG: REMOVAL PROPOSED - submission #{submission_number}")
            logger.info(
                f"Cleanup review: Proposing removal of submission #{submission_number} - "
                f"{reasoning[:200]}..."
            )
            
            return {
                "submission_number": submission_number,
                "reasoning": reasoning
            }
            
        except (FreeModelExhaustedError, ContextAllocationError):
            raise
        except RetryableProviderError:
            raise
        except ProviderRepairRequiredError:
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"CLEANUP DEBUG: EXCEPTION in perform_cleanup_review: {e}", exc_info=True)
            logger.error(f"Cleanup review failed: {e}", exc_info=True)
            return None
    
    async def validate_removal(
        self,
        submission_number: int,
        submission_content: str,
        removal_reasoning: str
    ) -> bool:
        """
        Validate a proposed submission removal.
        
        CRITICAL: This method NEVER skips or fails due to prompt size. If submissions are
        too large for direct injection, it uses RAG to retrieve relevant context.
        
        Args:
            submission_number: Number of submission proposed for removal
            submission_content: Content of the submission
            removal_reasoning: Reasoning for proposed removal
            
        Returns:
            True if removal should proceed, False otherwise
        """
        try:
            logger.info("=" * 60)
            logger.info("CLEANUP DEBUG: ========== PHASE 2: REMOVAL VALIDATION START ==========")
            logger.info("=" * 60)
            
            logger.info(f"CLEANUP DEBUG: Validating removal of submission #{submission_number}")
            logger.info(f"CLEANUP DEBUG: Submission content length: {len(submission_content)} chars")
            logger.info(f"CLEANUP DEBUG: Removal reasoning length: {len(removal_reasoning)} chars")
            logger.debug(f"CLEANUP DEBUG: Submission content preview:\n{submission_content[:500]}...")
            logger.debug(f"CLEANUP DEBUG: Removal reasoning:\n{removal_reasoning}")
            
            # Get all submissions for context, as the model may see them
            all_submissions = await self._cleanup_submissions_context()
            logger.info(f"CLEANUP DEBUG: Full database context length: {len(all_submissions)} chars")
            
            # Use context allocator to handle large databases via RAG
            # CRITICAL: This NEVER skips - it uses RAG when content is too large
            context_result = await context_allocator.allocate_cleanup_review_context(
                user_prompt=self.user_prompt,
                json_schema=get_removal_validation_json_schema(),
                system_prompt=get_removal_validation_system_prompt(),
                all_submissions_formatted=all_submissions,
                user_files_content=self.user_files_content or {},
                submission_proposed_for_removal=submission_content
            )
            
            rag_context = context_result["rag_context"]
            submissions_ragged = context_result["submissions_ragged"]
            
            if submissions_ragged:
                logger.info(
                    f"CLEANUP DEBUG: Submissions too large for direct injection - using RAG retrieval. "
                    f"RAG evidence available: {rag_context is not None and rag_context.text}"
                )
            else:
                logger.info("CLEANUP DEBUG: All submissions fit in direct injection")
            
            # Build the removal validation prompt
            # If submissions were RAGed, we pass empty string for all_submissions and use rag_evidence
            if submissions_ragged:
                # Get RAG evidence text
                rag_evidence = rag_context.text if rag_context and rag_context.text else ""
                
                prompt = build_removal_validation_prompt(
                    user_prompt=self.user_prompt,
                    submission_number=submission_number,
                    submission_content=submission_content,
                    removal_reasoning=removal_reasoning,
                    all_submissions_formatted="[Database too large for direct injection - see retrieved evidence below]",
                    rag_evidence=rag_evidence
                )
                logger.info(f"CLEANUP DEBUG: Built removal validation prompt WITH RAG evidence, length: {len(prompt)} chars")
            else:
                prompt = build_removal_validation_prompt(
                    user_prompt=self.user_prompt,
                    submission_number=submission_number,
                    submission_content=submission_content,
                    removal_reasoning=removal_reasoning,
                    all_submissions_formatted=all_submissions
                )
                logger.info(f"CLEANUP DEBUG: Built removal validation prompt with direct injection, length: {len(prompt)} chars")
            prompt = with_validator_hook(prompt, self.solution_path_manager)
            
            # Verify prompt size (should now always fit due to RAG handling)
            from backend.shared.utils import count_tokens
            actual_prompt_tokens = count_tokens(prompt)
            max_allowed_tokens = rag_config.get_available_input_tokens(context_allocator.validator_context_window, rag_config.validator_max_output_tokens)
            
            logger.info(f"CLEANUP DEBUG: Final prompt tokens: {actual_prompt_tokens}, Max allowed: {max_allowed_tokens}")
            
            # This should no longer happen due to RAG handling, but log if it does
            if actual_prompt_tokens > max_allowed_tokens:
                logger.error(
                    f"CLEANUP DEBUG: UNEXPECTED - Prompt still too large after RAG ({actual_prompt_tokens} > {max_allowed_tokens}). "
                    f"This indicates a bug in context allocation. Proceeding anyway."
                )
            
            logger.info(f"CLEANUP DEBUG: Prompt size OK, sending to LLM model: {self.model_name}")
            logger.info(f"Removal validation: Validating proposed removal of submission #{submission_number}")
            
            # Generate task ID for tracking and boost support
            task_id = self.get_current_task_id()
            self.task_sequence += 1
            
            # Notify task started (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("started", task_id)
            
            # Generate validation using api_client_manager for boost support
            logger.info(f"CLEANUP DEBUG: Calling LLM with max_tokens={rag_config.validator_max_output_tokens}, task_id={task_id}")
            try:
                response = await api_client_manager.generate_completion(
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=rag_config.validator_max_output_tokens
                )
            except ProviderContextLengthError as api_error:
                raise ContextAllocationError.from_provider_error(
                    api_error,
                    "Validator context overflow or provider context mismatch during cleanup removal validation: "
                    "the provider rejected the mandatory validation prompt as too large.",
                    context_window=context_allocator.validator_context_window,
                    output_reserve=rag_config.validator_max_output_tokens,
                ) from api_error
            except Exception as api_error:
                logger.error(f"CLEANUP DEBUG: API call failed: {api_error}")
                # Notify task completed even on failure
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                raise
            
            # Notify task completed (for workflow panel)
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            logger.info(f"CLEANUP DEBUG: LLM response received: {response is not None}")
            
            if not response or not response.get("choices"):
                logger.error("CLEANUP DEBUG: NO RESPONSE FROM LLM - response is None or has no choices")
                logger.error(f"CLEANUP DEBUG: Raw response object: {response}")
                logger.error("Removal validation: No response from LLM")
                return False
            
            logger.info(f"CLEANUP DEBUG: Response has {len(response.get('choices', []))} choices")
            
            # Extract content from either 'content' or 'reasoning' field
            message = response["choices"][0]["message"]
            llm_output = extract_message_text(message)
            
            logger.info(f"CLEANUP DEBUG: LLM output length: {len(llm_output)} chars")
            logger.info(f"CLEANUP DEBUG: Raw LLM output (first 1000 chars):\n{llm_output[:1000]}")
            if len(llm_output) > 1000:
                logger.debug(f"CLEANUP DEBUG: Full LLM output:\n{llm_output}")
            
            # Parse JSON
            try:
                logger.info("CLEANUP DEBUG: Attempting to parse JSON from LLM output...")
                parsed = parse_json(llm_output)
                logger.info(f"CLEANUP DEBUG: JSON parsed successfully: {parsed}")
            except Exception as e:
                logger.warning(f"CLEANUP DEBUG: JSON PARSE FAILED: {e}")
                logger.warning(f"CLEANUP DEBUG: Raw output that failed to parse:\n{llm_output}")
                logger.warning(f"Removal validation: JSON parse failed: {e}")
                parsed = await self._retry_validator_json_parse(
                    prompt, llm_output, task_id
                )
                if parsed is None:
                    return False
            decision = parsed.get("decision", "reject")
            if decision not in {"accept", "reject"}:
                logger.warning("Removal validation: invalid decision %r", decision)
                return False
            await enqueue_optional_update(
                parsed,
                self.solution_path_manager,
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="cleanup_removal_validation",
                source_decision=decision,
            )

            reasoning = parsed.get("reasoning", "")
            
            logger.info(f"CLEANUP DEBUG: Parsed fields - decision={decision}")
            logger.info(f"CLEANUP DEBUG: Reasoning (first 300 chars): {reasoning[:300]}")
            
            if decision == "accept":
                logger.info(f"CLEANUP DEBUG: REMOVAL APPROVED for submission #{submission_number}")
                logger.info(
                    f"Removal validation: APPROVED removal of submission #{submission_number} - "
                    f"{reasoning[:200]}..."
                )
                return True
            else:
                logger.info(f"CLEANUP DEBUG: REMOVAL REJECTED for submission #{submission_number}")
                logger.info(
                    f"Removal validation: REJECTED removal of submission #{submission_number} - "
                    f"{reasoning[:200]}..."
                )
                return False
                
        except (FreeModelExhaustedError, ContextAllocationError):
            raise
        except RetryableProviderError:
            raise
        except ProviderRepairRequiredError:
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"CLEANUP DEBUG: EXCEPTION in validate_removal: {e}", exc_info=True)
            logger.error(f"Removal validation failed: {e}", exc_info=True)
            return False
    
    async def get_submission_content(self, submission_number: int) -> Optional[str]:
        """
        Get the content of a specific submission by number.
        
        Args:
            submission_number: The submission number to retrieve
            
        Returns:
            The submission content if found, None otherwise
        """
        return await shared_training_memory.get_submission_content(submission_number)

