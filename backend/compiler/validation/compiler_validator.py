"""
Compiler validator - validates document edits for coherence, rigor, and placement.
"""
import logging
import uuid
from typing import Optional, Dict, Any, Callable, Tuple

from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.models import CompilerSubmission, CompilerValidationResult
from backend.shared.json_parser import parse_json, sanitize_model_output_for_retry_context
from backend.shared.model_output_contract import (
    ModelOutputContractError,
    report_model_output_normalizations,
)
from backend.shared.response_extraction import extract_message_text
from backend.shared.utils import count_tokens
from backend.compiler.memory.paper_memory import (
    paper_memory,
    PAPER_ANCHOR,
    THEOREMS_APPENDIX_END,
    THEOREMS_APPENDIX_START,
)
from backend.compiler.memory.outline_memory import outline_memory

logger = logging.getLogger(__name__)


CLAIM_TYPE_VALIDATION_RULES = """CLAIM-TYPE AND DOMAIN-APPROPRIATE VALIDATION (CRITICAL):
- Classify each substantive claim by the standard that can actually establish it; a submission may contain several claim types.
- Mathematical/theoretical claims require a sound derivation or proof, or clearly stated assumptions and a correctly delimited conjectural/conditional status. Check definitions, quantifiers, edge cases, and inferential steps when applicable.
- Literature/historical claims require an explicit in-text citation identifying the external source. Vague authority phrases such as "studies show" are insufficient, and citations must not be invented.
- Empirical claims include measured outcomes, benchmark numbers, latency, throughput, speedups, accuracy, perplexity, ablations, hardware metrics, datasets, and experimental observations. Established empirical claims require an explicit external citation or a provided artifact; otherwise they must be framed as hypotheses, predictions, targets, protocols, or proposed evaluations.
- Artifact claims include statements that code, kernels, experiments, logs, datasets, reproductions, or implementations exist or have particular behavior. They require a cited or provided inspectable artifact; a proposed artifact must be labeled as proposed.
- Engineering/software claims require a technically coherent mechanism, explicit requirements and constraints, compatible interfaces, feasible resource assumptions, relevant complexity or performance reasoning, failure-mode analysis, and a verification/evaluation route. A design is not validated merely because it is plausible prose.
- Strategic/policy/causal claims require an explicit objective, actors and constraints, a defensible causal model, intervention mechanism, assumptions, countervailing effects and risks, and measurable evaluation or falsification criteria. Correlation, intention, or narrative plausibility alone does not establish causation.
- Accept mixed or other domain claims under the strongest applicable standard: factual accuracy, logical validity, methodological soundness, provenance, feasibility, and independent checkability.
- Reject fabricated evidence, citations, experiments, metrics, datasets, implementations, capabilities, guarantees, or causal certainty."""

MATHEMATICAL_RIGOR_CLAIM_RULES = """CLAIM TYPE VALIDATION (CRITICAL):
- Mathematical and theoretical claims are acceptable only when supported by sound derivation, proof, or explicit assumptions in the document.
- Literature claims require explicit in-text citations identifying the external source; vague authority claims are insufficient.
- Empirical or artifact claims may be stated as established fact only when backed by an explicit citation or provided artifact.
- Without that support, empirical or artifact material must remain a hypothesis, expected benefit, proposed validation, limitation, or future work.
- Reject invented citations, experiments, metrics, datasets, code artifacts, or mathematical support."""

PRIMARY_VALIDATION_FINAL_REMINDER = (
    "\n\nFINAL RESPONSE REQUIREMENT: Return exactly one JSON object matching "
    "the primary validation schema above. The primary decision and required "
    "boolean checks are authoritative; any optional advisory extension must "
    "not replace, weaken, or contradict them."
)


def _diagnostic_char_info(text: str, max_chars: int = 100) -> str:
    """
    Generate diagnostic information about a string's characters.
    Used for debugging old_string matching failures.
    """
    if not text:
        return "[EMPTY STRING]"
    
    info_parts = []
    info_parts.append(f"length={len(text)}")
    
    # Check for special characters
    special_chars = []
    for i, char in enumerate(text[:max_chars]):
        code = ord(char)
        # Flag non-ASCII printable characters
        if code < 32 and code not in (9, 10, 13):  # Allow tab, newline, carriage return
            special_chars.append(f"pos{i}:0x{code:02X}({repr(char)})")
        elif code > 127:
            special_chars.append(f"pos{i}:U+{code:04X}({repr(char)})")
    
    if special_chars:
        info_parts.append(f"special_chars=[{', '.join(special_chars[:10])}{'...' if len(special_chars) > 10 else ''}]")
    
    # Line ending analysis
    crlf_count = text.count('\r\n')
    lf_only_count = text.count('\n') - crlf_count
    cr_only_count = text.count('\r') - crlf_count
    if crlf_count or cr_only_count:
        info_parts.append(f"line_endings(CRLF={crlf_count}, LF={lf_only_count}, CR={cr_only_count})")
    
    # Whitespace analysis
    tab_count = text.count('\t')
    double_space_count = text.count('  ')
    if tab_count:
        info_parts.append(f"tabs={tab_count}")
    if double_space_count:
        info_parts.append(f"double_spaces={double_space_count}")
    
    # First/last chars (repr to show escapes)
    first_20 = repr(text[:20])
    last_20 = repr(text[-20:]) if len(text) > 40 else ""
    info_parts.append(f"first20={first_20}")
    if last_20:
        info_parts.append(f"last20={last_20}")
    
    return " | ".join(info_parts)


def normalize_unicode_hyphens(text: str) -> str:
    """
    Normalize Unicode hyphen/dash variants to ASCII hyphen-minus.
    
    This fixes the issue where LLMs output ASCII hyphens but documents
    contain Unicode dashes (en-dash, em-dash, non-breaking hyphen, etc.).
    
    Unicode dash/hyphen characters normalized:
    - U+2010 HYPHEN
    - U+2011 NON-BREAKING HYPHEN  
    - U+2012 FIGURE DASH
    - U+2013 EN DASH
    - U+2014 EM DASH
    - U+2015 HORIZONTAL BAR
    - U+2212 MINUS SIGN
    - U+FE58 SMALL EM DASH
    - U+FE63 SMALL HYPHEN-MINUS
    - U+FF0D FULLWIDTH HYPHEN-MINUS
    """
    if not text:
        return text
    
    # Map of Unicode dashes to ASCII hyphen-minus (U+002D)
    dash_chars = '\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d'
    ascii_hyphen = '-'
    
    result = text
    for dash in dash_chars:
        result = result.replace(dash, ascii_hyphen)
    
    return result


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace to handle LaTeX double-spacing convention.
    
    LaTeX academic writing uses double spaces after sentence-ending periods.
    This function collapses multiple consecutive spaces to single space
    while preserving newlines.
    
    This fixes the issue where LLMs output single-spaced text but documents
    contain double-spaced academic formatting.
    """
    if not text:
        return text
    
    import re
    # Collapse 2+ consecutive spaces to single space
    # Pattern: '  +' matches 2 or more spaces
    return re.sub(r'  +', ' ', text)


def normalize_all_whitespace(text: str) -> str:
    """
    Collapse all whitespace runs (spaces, newlines, tabs) to a single space.
    
    Handles the mismatch where models output paragraph breaks as '\\n\\n' but
    the document has a single space (or vice versa). Used as a fallback after
    the space-only normalization fails.
    """
    if not text:
        return text
    
    import re
    return re.sub(r'\s+', ' ', text)


def normalize_backslashes_for_matching(text: str) -> str:
    """
    Collapse runs of 2+ consecutive backslashes to a single backslash for comparison.

    Handles model over-escaping quirks where the model writes \\\\mathbb in JSON
    (resulting in \\mathbb after json.loads) but the document has \\mathbb (single
    backslash). This is a final-resort normalization layer used only when all other
    matching strategies fail.
    """
    if not text:
        return text
    import re
    return re.sub(r'\\{2,}', r'\\', text)


def find_with_normalized_hyphens(needle: str, haystack: str) -> Tuple[int, str]:
    """
    Find needle in haystack, using Unicode hyphen normalization if exact match fails.
    
    Returns:
        Tuple of (position, actual_text_in_haystack)
        - position: Index where found (-1 if not found)
        - actual_text_in_haystack: The actual text from haystack that matched
          (may have different Unicode characters than needle)
    """
    # First try exact match
    pos = haystack.find(needle)
    if pos >= 0:
        logger.debug(f"EXACT_MATCH_SUCCESS: old_string found at position {pos}")
        return (pos, needle)
    
    # === DIAGNOSTIC LOGGING FOR FAILED EXACT MATCH ===
    logger.warning(f"EXACT_MATCH_FAILED - Starting diagnostics...")
    logger.warning(f"   NEEDLE: {_diagnostic_char_info(needle)}")
    logger.warning(f"   HAYSTACK: {_diagnostic_char_info(haystack, max_chars=50)}")
    
    # Normalize both and try again
    normalized_needle = normalize_unicode_hyphens(needle)
    normalized_haystack = normalize_unicode_hyphens(haystack)
    
    pos = normalized_haystack.find(normalized_needle)
    if pos >= 0:
        # Found with normalization - extract actual text from original haystack
        # The length should be the same since we only replace 1-char with 1-char
        actual_text = haystack[pos:pos + len(needle)]
        logger.info(f"HYPHEN_NORMALIZED_MATCH: Found at pos {pos}")
        logger.debug(f"   Unicode hyphen normalization matched: '{needle[:50]}...' found as '{actual_text[:50]}...'")
        return (pos, actual_text)
    
    # Try whitespace normalization (3rd layer - handles LaTeX double-spacing)
    ws_needle = normalize_whitespace(normalized_needle)
    ws_haystack = normalize_whitespace(normalized_haystack)
    
    ws_pos = ws_haystack.find(ws_needle)
    if ws_pos >= 0:
        # Found with whitespace normalization - use regex to find actual occurrence in original
        # Convert normalized needle to pattern that allows flexible whitespace
        import re
        escaped = re.escape(ws_needle)
        # Replace single spaces with pattern that matches 1+ whitespace chars
        flexible_pattern = escaped.replace(r'\ ', r'\s+')
        
        match = re.search(flexible_pattern, haystack)
        if match:
            actual_text = match.group(0)
            logger.info(f"WHITESPACE_NORMALIZED_MATCH: Found at pos {match.start()}")
            logger.debug(f"   Whitespace normalization matched: '{needle[:50]}...' found as '{actual_text[:50]}...'")
            return (match.start(), actual_text)

    # Try full whitespace normalization (3b layer - handles newline vs space mismatches)
    # Models may output \n\n where the document has a single space, or vice versa.
    # Collapses ALL whitespace runs (spaces, newlines, tabs) to a single space.
    aws_needle = normalize_all_whitespace(normalized_needle)
    aws_haystack = normalize_all_whitespace(normalized_haystack)

    aws_pos = aws_haystack.find(aws_needle)
    if aws_pos >= 0:
        import re
        escaped = re.escape(aws_needle)
        flexible_pattern = escaped.replace(r'\ ', r'\s+')

        match = re.search(flexible_pattern, haystack)
        if match:
            actual_text = match.group(0)
            logger.info(f"ALL_WHITESPACE_NORMALIZED_MATCH: Found at pos {match.start()}")
            logger.debug(f"   All-whitespace normalization matched: '{needle[:50]}...' found as '{actual_text[:50]}...'")
            return (match.start(), actual_text)

    # Try backslash normalization (4th layer - handles model over-escaping quirks)
    # e.g., model writes \\\\mathbb in JSON -> \\mathbb after json.loads, but document has \mathbb
    bs_needle = normalize_backslashes_for_matching(aws_needle)
    bs_haystack = normalize_backslashes_for_matching(aws_haystack)

    if bs_needle != aws_needle:  # Only attempt if backslash normalization actually changed the needle
        bs_pos = bs_haystack.find(bs_needle)
        if bs_pos >= 0:
            # Convert normalized needle to a regex that allows 1+ backslashes wherever
            # the normalized form has a single backslash
            import re
            escaped = re.escape(bs_needle)
            # re.escape converts \ to \\, so replace \\\\ (escaped single backslash) with \\\\+
            flexible_pattern = escaped.replace('\\\\', '\\\\+')
            match = re.search(flexible_pattern, haystack)
            if match:
                actual_text = match.group(0)
                # Safety: ensure this actual text is unique in the document
                # (uniqueness is re-checked by the caller, but log ambiguity here)
                occurrence_count = haystack.count(actual_text)
                if occurrence_count == 1:
                    logger.warning(
                        f"BACKSLASH_NORMALIZED_MATCH: Exact/hyphen/whitespace match failed but found "
                        f"unique backslash-normalized match at pos {match.start()}. "
                        f"This indicates a model over-escaping quirk."
                    )
                    logger.warning(f"  Model provided (normalized): {repr(bs_needle[:100])}...")
                    logger.warning(f"  Document actual: {repr(actual_text[:100])}...")
                    return (match.start(), actual_text)
                else:
                    logger.warning(
                        f"BACKSLASH_NORMALIZED_MATCH: Found backslash-normalized match but "
                        f"actual text appears {occurrence_count} times - ambiguous, skipping."
                    )

    # === DEEP DIAGNOSTICS FOR COMPLETE FAILURE ===
    logger.warning(f"MATCH_FAILED_COMPLETELY - Deep diagnostic analysis:")
    logger.warning(f"   Needle FULL:\n{needle}")
    logger.warning(f"   Needle (first 200 chars repr): {repr(needle[:200])}")
    logger.warning(f"   Needle (last 200 chars repr): {repr(needle[-200:])}")
    logger.warning(f"   Haystack (first 200 chars): {repr(haystack[:200])}")
    logger.warning(f"   Haystack (last 200 chars): {repr(haystack[-200:])}")
    
    found_any_issue = False
    
    # Check for whitespace-only differences
    needle_no_ws = ''.join(needle.split())
    haystack_no_ws = ''.join(haystack.split())
    if needle_no_ws in haystack_no_ws:
        found_any_issue = True
        logger.warning(f"   WHITESPACE_DIFF_DETECTED: Match found when ALL whitespace stripped!")
        # Try to find approximate location
        ws_pos = haystack_no_ws.find(needle_no_ws)
        logger.warning(f"   Whitespace-stripped match at pos {ws_pos} (in stripped version)")
        
        # Try to show actual difference
        # Find first divergence point
        for i, (n_char, h_char) in enumerate(zip(needle[:200], haystack[:200])):
            if n_char != h_char:
                logger.warning(f"   First char diff at pos {i}: needle=0x{ord(n_char):02X}({repr(n_char)}) vs haystack=0x{ord(h_char):02X}({repr(h_char)})")
                # Show context around divergence
                context_start = max(0, i - 10)
                context_end = min(len(needle), i + 10)
                logger.warning(f"   Needle around diff: {repr(needle[context_start:context_end])}")
                if i < len(haystack):
                    context_end_h = min(len(haystack), i + 10)
                    logger.warning(f"   Haystack around diff: {repr(haystack[context_start:context_end_h])}")
                break
    
    # Check for line ending differences specifically
    needle_lf = needle.replace('\r\n', '\n').replace('\r', '\n')
    haystack_lf = haystack.replace('\r\n', '\n').replace('\r', '\n')
    if needle_lf in haystack_lf:
        found_any_issue = True
        logger.warning(f"   LINE_ENDING_DIFF_DETECTED: Match found when line endings normalized to LF!")
    
    # Check for leading/trailing whitespace differences
    needle_stripped = needle.strip()
    if needle_stripped != needle:
        if needle_stripped in haystack:
            found_any_issue = True
            logger.warning(f"   LEADING_TRAILING_WS_DIFF: Match found when needle stripped! needle has {len(needle) - len(needle_stripped)} extra ws chars")
    
    # Check for partial matches (first 50 chars of needle)
    partial_needle = needle[:50] if len(needle) > 50 else needle
    if partial_needle in haystack:
        found_any_issue = True
        partial_pos = haystack.find(partial_needle)
        logger.warning(f"   PARTIAL_MATCH: First 50 chars of needle found at haystack pos {partial_pos}")
        logger.warning(f"   Haystack context at partial match: {repr(haystack[partial_pos:partial_pos+100])}")
    
    # If NO diagnostic found anything, explicitly state that
    if not found_any_issue:
        logger.warning(f"   NO_MATCH_FOUND: Text does not exist in document, even with whitespace/line-ending normalization")
        logger.warning(f"   This suggests the model is referencing text that was never written or was from a different document version")
        logger.warning(f"   Common causes: (1) Model hallucinated content, (2) Model referenced outline text instead of paper text, (3) Content was removed in prior edit")
    
    return (-1, "")


class ValidatorContractError(ModelOutputContractError):
    """Raised only when model output violates the validator JSON contract.

    It is operational, never a semantic rejection: the compiler re-validates the
    same submission instead of writing it into submitter rejection feedback.
    """

    def __init__(self, summary: str, **kwargs: Any) -> None:
        kwargs.setdefault("role", "compiler_validator")
        super().__init__(summary, **kwargs)


class ValidatorPromptTooLargeError(ValueError):
    """The assembled validator prompt cannot fit the validator's input budget.

    The submission under review is mandatory direct context, so this follows the
    compiler's context-overflow lifecycle rather than becoming a rejection.
    """

    def __init__(self, *, required_tokens: int, available_tokens: int, subject: str = "submission") -> None:
        self.required_tokens = required_tokens
        self.available_tokens = available_tokens
        super().__init__(
            f"Compiler validator prompt too large for {subject} validation "
            f"({required_tokens} tokens > {available_tokens} tokens available)"
        )


def _contract_error_from(error: BaseException) -> ModelOutputContractError:
    """Return a model-safe contract error for any parse or shape failure."""
    if isinstance(error, ModelOutputContractError):
        return error
    return ModelOutputContractError.syntax(error, role="compiler_validator")


class CompilerValidator:
    """
    Validates compiler submissions.
    - Checks coherence (grammatical + holistic)
    - Checks rigor maintenance
    - Checks placement context validity
    - Checks non-redundancy
    """

    @property
    def user_prompt(self) -> str:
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
        websocket_broadcaster: Optional[Callable] = None,
        proof_database_store=None,
        solution_path_manager=None,
        proof_context_requesting_run_id: str = "",
    ):
        self.model_name = model_name
        self._base_user_prompt = user_prompt
        self._proof_database_store = proof_database_store
        self._proof_context_requesting_run_id = proof_context_requesting_run_id
        self.websocket_broadcaster = websocket_broadcaster
        self.solution_path_manager = solution_path_manager
        self._initialized = False
        
        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "compiler_validator"
        self.task_tracking_callback: Optional[Callable] = None
    
    def set_task_tracking_callback(self, callback: Callable) -> None:
        """Set callback for task tracking (workflow panel integration)."""
        self.task_tracking_callback = callback
    
    def get_current_task_id(self) -> str:
        """Get the task ID for the current/next API call."""
        return f"comp_val_{self.task_sequence:03d}"
    
    async def initialize(self) -> None:
        """Initialize validator."""
        if self._initialized:
            return
        
        self._initialized = True
        logger.info(f"Compiler validator initialized with model: {self.model_name}")
    
    
    @staticmethod
    def _validate_primary_validation_contract(
        parsed: Any,
        *,
        require_checks: bool,
    ) -> Dict[str, Any]:
        """Validate only the primary response fields used by the compiler.

        Optional extensions such as ``solution_path_update`` deliberately remain
        outside this contract so their omission or malformed content cannot alter
        an otherwise valid primary decision.
        """
        if not isinstance(parsed, dict):
            raise ValidatorContractError(
                "Validation response must be a JSON object",
                stage="shape",
            )

        def field_stage(field: str) -> str:
            return "invalid_value" if field in parsed else "missing_key"

        decision = parsed.get("decision")
        if decision not in {"accept", "reject"}:
            raise ValidatorContractError(
                "decision must be exactly 'accept' or 'reject'",
                stage=field_stage("decision"),
                invalid_fields=("decision",),
            )

        reasoning = parsed.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValidatorContractError(
                "reasoning must be a non-empty string",
                stage=field_stage("reasoning"),
                invalid_fields=("reasoning",),
            )

        if require_checks:
            for field in ("coherence_check", "rigor_check", "placement_check"):
                if type(parsed.get(field)) is not bool:
                    raise ValidatorContractError(
                        f"{field} must be a boolean",
                        stage=field_stage(field),
                        invalid_fields=(field,),
                    )

        return parsed
    
    async def _parse_primary_validation(
        self,
        response: str,
        *,
        require_checks: bool,
        task_id: str,
    ) -> Dict[str, Any]:
        """Parse one validator reply and publish any visible normalization."""
        if not str(response or "").strip():
            raise ValidatorContractError("The validation response was empty", stage="syntax")
        repairs: list = []
        parsed = parse_json(response, repairs=repairs)
        result = self._validate_primary_validation_contract(
            parsed,
            require_checks=require_checks,
        )
        # Published only once the reply is accepted.
        await report_model_output_normalizations(self.role_id, repairs, task_id=task_id)
        return result

    @staticmethod
    def _final_contract_error(
        summary: str,
        cause: ModelOutputContractError,
    ) -> ValidatorContractError:
        """Name the failed fields of the last attempt on the terminal error."""
        return ValidatorContractError(
            f"{summary} ({cause.summary.rstrip('.')})" if cause.summary else summary,
            stage=cause.stage,
            item_path=cause.item_path,
            item_id=cause.item_id,
            missing_keys=cause.missing_keys,
            unknown_keys=cause.unknown_keys,
            invalid_fields=cause.invalid_fields,
            problems=cause.problems,
            repairs_applied=cause.repairs_applied,
        )

    async def _parse_json_with_retry(
        self, 
        response: str, 
        original_prompt: str,
        system_prompt: str,
        retry_count: int = 0,
        *,
        require_checks: bool = True,
        task_id: str = "",
    ) -> Dict[str, Any]:
        """
        Parse JSON with a single conversational retry on failure.
        
        Uses api_client_manager for retry calls to ensure boost/fallback work correctly.
        Only ONE retry is attempted to prevent cascading failures when the coordinator
        also has retry logic at the phase level.
        
        Flow:
        1. Attempt parse via parse_json()
        2. If fails: ask LLM to reformat via conversation (single attempt)
        3. If still invalid: raise ``ValidatorContractError``. That is an
           operational failure the caller re-validates, never a rejection.

        Args:
            response: LLM response to parse
            original_prompt: Original prompt that generated response
            system_prompt: System prompt used (for context, not actively used in retry)
            retry_count: Current retry attempt (0-indexed) - kept for API compatibility
        
        Returns:
            Parsed and structurally valid primary response dict
        """
        task_id = task_id or self.get_current_task_id()
        # First attempt: try to parse JSON directly
        try:
            return await self._parse_primary_validation(
                response,
                require_checks=require_checks,
                task_id=task_id,
            )

        except Exception as first_error:
            parse_error = _contract_error_from(first_error)
            logger.warning(f"CompilerValidator: JSON parse failed, attempting single retry: {parse_error}")

            # If already in a retry, fail closed instead of inferring a decision
            # from malformed prose.
            if retry_count > 0:
                raise self._final_contract_error(
                    "Validation JSON contract remained invalid after retry",
                    parse_error,
                ) from first_error

            # Build retry prompt asking for reformatted JSON. Keep failed-output
            # context, but sanitize it before any replay in prompt or assistant turn.
            max_failed_output_chars = 2000  # ~500 tokens - enough for error context
            failed_output_preview = sanitize_model_output_for_retry_context(
                response,
                max_chars=max_failed_output_chars,
            )
            reparse_prompt = (
                "Your previous response could not be parsed as valid JSON.\n\n"
                f"YOUR PREVIOUS RESPONSE:\n{failed_output_preview}\n\n"
                f"PARSE ERROR: {str(parse_error)}\n\n"
                "Please provide the exact same validation decision in valid JSON format.\n"
                "Retain the one valid optional top-level `solution_path_update` from "
                "your previous response if present; omission remains valid.\n"
                "CRITICAL: Properly escape backslashes (use \\\\) and quotes (use \\\").\n"
                "Respond with ONLY the corrected JSON, no explanation."
            )
            
            # Single retry using api_client_manager (supports boost/fallback)
            try:
                retry_task_id = f"{task_id}_retry"

                # Calculate if conversation fits in context window
                from backend.shared.config import system_config, rag_config
                prompt_tokens = count_tokens(original_prompt)
                preview_tokens = count_tokens(failed_output_preview)
                retry_prompt_tokens = count_tokens(reparse_prompt)
                conversation_tokens = prompt_tokens + preview_tokens + retry_prompt_tokens
                max_input = rag_config.get_available_input_tokens(system_config.compiler_validator_context_window, system_config.compiler_validator_max_output_tokens)
                
                if conversation_tokens > max_input:
                    # Too large - just retry with original prompt
                    logger.warning(
                        f"CompilerValidator: Retry conversation too large ({conversation_tokens} > {max_input}), "
                        f"using simple retry without conversation context"
                    )
                    retry_response = await api_client_manager.generate_completion(
                        task_id=retry_task_id,
                        role_id=self.role_id,
                        model=self.model_name,
                        messages=[{"role": "user", "content": original_prompt}],
                        max_tokens=system_config.compiler_validator_max_output_tokens
                    )
                else:
                    # Build conversation with truncated failed output
                    retry_response = await api_client_manager.generate_completion(
                        task_id=retry_task_id,
                        role_id=self.role_id,
                        model=self.model_name,
                        messages=[
                            {"role": "user", "content": original_prompt},
                            {"role": "assistant", "content": failed_output_preview},
                            {"role": "user", "content": reparse_prompt}
                        ],
                        max_tokens=system_config.compiler_validator_max_output_tokens  # Respect max_tokens on retry
                    )
                
                if not retry_response.get("choices"):
                    logger.error("CompilerValidator: Retry request returned no choices")
                    raise ValidatorContractError(
                        "Validation JSON retry returned no choices",
                        stage="syntax",
                    )

                message = retry_response["choices"][0]["message"]
                retry_output = extract_message_text(message)

                try:
                    parsed = await self._parse_primary_validation(
                        retry_output,
                        require_checks=require_checks,
                        task_id=retry_task_id,
                    )
                    logger.info("CompilerValidator: Retry succeeded!")
                    return parsed
                except Exception as retry_parse_error:
                    logger.warning(f"CompilerValidator: Retry parse failed: {retry_parse_error}")
                    raise self._final_contract_error(
                        "Validation JSON contract remained invalid after bounded retry",
                        _contract_error_from(retry_parse_error),
                    ) from retry_parse_error

            except RetryableProviderError:
                raise
            except Exception as retry_error:
                logger.error(f"CompilerValidator: Retry request failed - {retry_error}")
                raise
    
    @staticmethod
    def _response_text(response: Dict[str, Any]) -> str:
        """Return the reply text, or "" when the reply carried no message."""
        choices = response.get("choices") if isinstance(response, dict) else None
        if not choices or not choices[0].get("message"):
            logger.error("CompilerValidator: LLM returned empty response structure")
            return ""
        return extract_message_text(choices[0]["message"])

    def _handle_protected_marker_old_string(
        self,
        submission: CompilerSubmission,
        document_to_check: str,
        document_name: str,
    ) -> Optional[CompilerValidationResult]:
        """Prevent edit operations from removing system-managed paper boundaries.

        Models may copy visible markers into old_string as context. For replace
        operations, if the marker block is only a suffix used to anchor a section,
        trim old_string back to the real editable content when that trimmed span
        is unique. Delete operations remain unsafe because they would remove
        content adjacent to a system boundary.
        """
        protected_markers = (
            THEOREMS_APPENDIX_START,
            THEOREMS_APPENDIX_END,
            PAPER_ANCHOR,
        )
        marker_positions = [
            submission.old_string.find(marker)
            for marker in protected_markers
            if marker in submission.old_string
        ]
        if not marker_positions:
            return None

        first_marker_pos = min(marker_positions)

        if submission.operation == "replace":
            trimmed_old = submission.old_string[:first_marker_pos].rstrip()
            if trimmed_old:
                normalized_doc = normalize_unicode_hyphens(document_to_check)
                normalized_trimmed = normalize_unicode_hyphens(trimmed_old)
                if normalized_doc.count(normalized_trimmed) == 1:
                    logger.warning(
                        "Pre-validation adjusted old_string to exclude system marker boundary "
                        "from replace target in %s",
                        document_name,
                    )
                    submission.old_string = trimmed_old
                    return None

        logger.warning(
            "Pre-validation failed: %s operation old_string includes a protected system marker",
            submission.operation,
        )
        return CompilerValidationResult(
            submission_id=submission.submission_id,
            decision="reject",
            reasoning=(
                "PROTECTED_MARKER_BOUNDARY: The old_string includes a system-managed "
                "paper boundary marker (the Theorems Appendix bracket or end-of-paper "
                "anchor). Replacing or deleting across that marker can corrupt the paper "
                "structure.\n\n"
                "FIX REQUIRED:\n"
                f"1. Use old_string from the editable {document_name} content only.\n"
                "2. Do not include Theorems Appendix bracket markers or the end-of-paper "
                "anchor in replace/delete targets.\n"
                "3. If you need marker context for placement, use a shorter unique "
                "old_string immediately before the marker."
            ),
            summary=f"old_string crosses protected system marker boundary in {document_name} (pre-validation)",
            coherence_check=True,
            rigor_check=True,
            placement_check=False,
            json_valid=True,
            validation_stage="pre-validation",
        )

    def _pre_validate_exact_string_match(
        self,
        submission: CompilerSubmission,
        current_paper: str,
        current_outline: Optional[str] = None
    ) -> Optional[CompilerValidationResult]:
        """
        Pre-validate exact string matching BEFORE calling LLM validator.
        
        This separates placement failures (old_string not found) from coherence failures.
        Returns None if pre-validation passes, or a rejection result if it fails.
        
        This is critical because:
        1. The LLM validator often conflates "string not found" with "incoherent content"
        2. Pre-validation provides immediate, specific feedback
        3. Saves an LLM API call when string matching will obviously fail
        
        For outline_update mode, checks against the outline instead of the paper.
        """
        # === DIAGNOSTIC LOGGING FOR PRE-VALIDATION START ===
        logger.info(f"PRE_VALIDATE_START: mode={submission.mode}, operation={submission.operation}")
        if submission.old_string:
            logger.info(f"   old_string preview: {repr(submission.old_string[:100])}{'...' if len(submission.old_string) > 100 else ''}")
            logger.debug(f"   old_string full: {repr(submission.old_string)}")
            logger.debug(f"   old_string diagnostics: {_diagnostic_char_info(submission.old_string)}")
        
        # Determine which document to check against based on mode
        if submission.mode == "outline_update":
            # For outline_update, check against the outline
            if not current_outline:
                # Can't pre-validate outline_update without the outline - skip pre-validation
                logger.debug("Skipping pre-validation for outline_update: no outline provided")
                return None
            document_to_check = current_outline
            document_name = "outline"
        else:
            # For all other modes (construction, review, rigor), check against the paper
            document_to_check = current_paper
            document_name = "document"
        
        logger.debug(f"   {document_name} length: {len(document_to_check) if document_to_check else 0} chars")
        
        # CRITICAL: Check for empty document FIRST
        # When document is empty, only full_content operation is valid
        document_is_empty = not document_to_check or not document_to_check.strip()
        
        if document_is_empty and submission.operation in ("replace", "insert_after", "delete"):
            logger.warning(f"Pre-validation failed: {document_name.capitalize()} is EMPTY but operation='{submission.operation}' requires existing content")
            return CompilerValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=(
                    f"EMPTY_{document_name.upper()}_ERROR: The {document_name} is currently EMPTY (0 chars). "
                    f"You used operation='{submission.operation}', but this operation requires existing text to match against.\n\n"
                    f"WHEN {document_name.upper()} IS EMPTY, YOU MUST USE operation='full_content'\n\n"
                    f"CORRECT JSON FORMAT FOR EMPTY {document_name.upper()}:\n"
                    f'{{\n'
                    f'  "needs_{"update" if submission.mode == "outline_update" else "construction"}": true,\n'
                    f'  "operation": "full_content",\n'
                    f'  "old_string": "",\n'
                    f'  "new_string": "Your actual content here...",\n'
                    f'  "reasoning": "Writing content using full_content since {document_name} is empty"\n'
                    f'}}\n\n'
                    f"FIX REQUIRED:\n"
                    f"1. Change operation from '{submission.operation}' to 'full_content'\n"
                    f"2. Set old_string to empty string \"\"\n"
                    f"3. Put your content in new_string"
                ),
                summary=f"{document_name.capitalize()} is empty - must use full_content operation, not {submission.operation} (pre-validation)",
                coherence_check=True,   # Not a coherence issue
                rigor_check=True,       # Not a rigor issue
                placement_check=False,  # THIS is the issue - wrong operation for empty document
                json_valid=True,
                validation_stage="pre-validation"
            )

        if (
            submission.operation == "full_content"
            and not document_is_empty
            and submission.mode != "outline_create"
        ):
            logger.warning(
                "Pre-validation failed: full_content cannot replace a non-empty %s",
                document_name,
            )
            return CompilerValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=(
                    "NON_EMPTY_FULL_CONTENT_ERROR: operation='full_content' is only "
                    f"valid when the {document_name} is empty. Replacing a populated "
                    f"{document_name} would discard existing work.\n\n"
                    "FIX REQUIRED:\n"
                    "1. Use replace, insert_after, or delete with an exact old_string.\n"
                    "2. Preserve all existing sections and system-managed markers."
                ),
                summary=(
                    f"full_content cannot replace a non-empty {document_name} "
                    "(pre-validation)"
                ),
                coherence_check=True,
                rigor_check=True,
                placement_check=False,
                json_valid=True,
                validation_stage="pre-validation",
            )
        
        # Only check operations that require old_string matching
        if submission.operation not in ("replace", "insert_after", "delete"):
            return None  # full_content doesn't need old_string
        
        # If no old_string provided for operations that need it
        if not submission.old_string:
            logger.warning(f"Pre-validation failed: {submission.operation} operation requires old_string but none provided")
            return CompilerValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"EXACT_MATCH_FAILURE: The '{submission.operation}' operation requires an 'old_string' field specifying the exact text to find in the {document_name}, but no old_string was provided.\n\nFIX REQUIRED:\n1. Provide the exact text you want to match in the 'old_string' field\n2. Include enough context (3-5 lines) to ensure unique matching\n3. The text must exist verbatim in the current {document_name}",
                summary=f"Missing old_string for {submission.operation} operation (pre-validation)",
                coherence_check=True,  # Not a coherence issue
                rigor_check=True,       # Not a rigor issue
                placement_check=False,  # THIS is the issue
                json_valid=True,
                validation_stage="pre-validation"
            )

        protected_marker_result = self._handle_protected_marker_old_string(
            submission,
            document_to_check,
            document_name,
        )
        if protected_marker_result is not None:
            return protected_marker_result
        
        # Check if old_string exists in the document (with Unicode hyphen normalization)
        pos, actual_text = find_with_normalized_hyphens(submission.old_string, document_to_check)
        correction_method = "exact" if pos >= 0 else None  # Track which matching method succeeded
        
        if pos < 0:
            # CONSECUTIVE FUZZY MATCHING FALLBACK: Try consecutive match before rejecting
            # Handles model-specific escaping quirks (over-escaping, under-escaping, etc.)
            # Requires 85% consecutive chars + tail anchor match for safety
            fuzzy_result = self._consecutive_fuzzy_match(submission.old_string, document_to_check, consecutive_threshold=0.85)
            
            if fuzzy_result:
                fuzzy_pos, fuzzy_text, similarity = fuzzy_result
                logger.warning(
                    f"CONSECUTIVE_MATCH_FALLBACK: Exact match failed but found unique consecutive match "
                    f"(consecutive={similarity:.1%}) at position {fuzzy_pos}"
                )
                logger.warning(f"  Model provided: {repr(submission.old_string[:100])}...")
                logger.warning(f"  Document actual: {repr(fuzzy_text[:100])}...")
                logger.warning("  Using consecutive match to proceed. This indicates a model escaping quirk.")
                
                # Use the consecutive matched text
                pos = fuzzy_pos
                actual_text = fuzzy_text
                correction_method = "consecutive_fuzzy"
                # Continue to uniqueness check below (don't return here)
            else:
                # No fuzzy match found - proceed with rejection checks
                
                # Check if the not-found text exists in the OUTLINE
                # This is a common mistake - models confuse outline content with paper content
                outline_confusion = False
                if current_outline and submission.mode != "outline_update":
                    outline_pos, _ = find_with_normalized_hyphens(submission.old_string, current_outline)
                    if outline_pos >= 0:
                        outline_confusion = True
                
                if outline_confusion:
                    # Provide targeted feedback for outline vs paper confusion
                    logger.warning(f"Pre-validation failed: old_string found in OUTLINE but not in PAPER (outline confusion)")
                    logger.warning(f"FULL old_string that failed to match paper:\n{submission.old_string}")
                    return CompilerValidationResult(
                        submission_id=submission.submission_id,
                        decision="reject",
                        reasoning=(
                            f"OUTLINE_VS_PAPER_CONFUSION: The text you referenced exists in the OUTLINE, not in the PAPER.\n\n"
                            f"YOUR old_string:\n'{submission.old_string[:200]}...'\n\n"
                            f"This text exists in CURRENT OUTLINE but has NOT been written to the PAPER yet.\n\n"
                            f"FIX REQUIRED:\n"
                            f"1. Review CURRENT DOCUMENT PROGRESS (the actual paper content)\n"
                            f"2. Use old_string from the PAPER, not from the OUTLINE\n"
                            f"3. If you want to write this outline section, use operation='insert_after' with text that EXISTS in the paper as your old_string anchor"
                        ),
                        summary="old_string found in OUTLINE not PAPER - use text from CURRENT DOCUMENT PROGRESS (pre-validation)",
                        coherence_check=True,
                        rigor_check=True,
                        placement_check=False,
                        json_valid=True,
                        validation_stage="pre-validation"
                    )
                
                # Try to find similar text to provide helpful feedback
                similar_text = self._find_similar_text(submission.old_string, document_to_check)
                
                if similar_text:
                    fix_suggestion = f"\n\nSIMILAR TEXT FOUND IN {document_name.upper()}:\n'{similar_text[:300]}...'\n\nFIX: Use the exact text from the {document_name} above."
                else:
                    fix_suggestion = f"\n\nNo similar text found. Verify the old_string matches something in the current {document_name} exactly."
                
                logger.warning(f"Pre-validation failed: old_string not found in {document_name}")
                logger.warning(f"FULL old_string that failed to match:\n{submission.old_string}")
                return CompilerValidationResult(
                    submission_id=submission.submission_id,
                    decision="reject",
                    reasoning=f"EXACT_MATCH_FAILURE: The old_string provided does not exist in the current {document_name}.\n\nOLD_STRING PROVIDED:\n'{submission.old_string[:200]}...'\n\nTHIS TEXT WAS NOT FOUND in the current {document_name}. The exact string matching system requires the old_string to exist VERBATIM.{fix_suggestion}",
                    summary=f"old_string not found in {document_name} (pre-validation)",
                    coherence_check=True,   # Not a coherence issue
                    rigor_check=True,        # Not a rigor issue  
                    placement_check=False,   # THIS is the issue
                    json_valid=True,
                    validation_stage="pre-validation"
                )
        
        # If correction was applied (consecutive fuzzy match or Unicode normalization), update old_string
        # This ensures the coordinator can apply the edit with the correct text
        if actual_text != submission.old_string:
            if correction_method == "consecutive_fuzzy":
                logger.info(f"Consecutive fuzzy match correction applied - updating old_string to actual document text")
            else:
                logger.info(f"Unicode hyphen normalization applied - updating old_string to actual document text")
            submission.old_string = actual_text
        
        # Check if old_string is unique (only appears once) - use normalized comparison
        normalized_doc = normalize_unicode_hyphens(document_to_check)
        normalized_old = normalize_unicode_hyphens(submission.old_string)
        match_count = normalized_doc.count(normalized_old)
        if match_count > 1:
            logger.warning(f"Pre-validation failed: old_string appears {match_count} times in {document_name} (not unique)")
            logger.warning(f"FULL old_string that matched multiple times:\n{submission.old_string}")
            return CompilerValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"EXACT_MATCH_FAILURE: The old_string appears {match_count} times in the {document_name}. It must be UNIQUE (appear exactly once).\n\nOLD_STRING:\n'{submission.old_string[:200]}...'\n\nFIX REQUIRED:\nInclude more surrounding context to make the match unique. For example:\n- Include the preceding paragraph or sentence\n- Include the section header above the target text\n- Use 3-5 lines of context instead of 1-2",
                summary=f"old_string matches {match_count} locations in {document_name}, not unique (pre-validation)",
                coherence_check=True,   # Not a coherence issue
                rigor_check=True,        # Not a rigor issue
                placement_check=False,   # THIS is the issue
                json_valid=True,
                validation_stage="pre-validation"
            )
        
        # Pre-validation passed
        logger.info(f"PRE_VALIDATE_SUCCESS: old_string found uniquely at position {pos}")
        return None
    
    def _consecutive_fuzzy_match(
        self,
        old_string: str,
        document: str,
        consecutive_threshold: float = 0.85,
    ) -> Optional[Tuple[int, str, float]]:
        """
        Fuzzy matching using consecutive character requirement + tail anchor.
        
        Requires:
        1. At least 85% of old_string appears consecutively in document
        2. Last max(20, 5%) characters match exactly
        3. Only one match meeting both criteria (uniqueness)
        
        Returns:
            (position, actual_text, match_percentage) if unique match found
            None otherwise
        """
        if not old_string or not document:
            return None
        
        old_len = len(old_string)
        
        # Calculate requirements
        min_consecutive = int(old_len * consecutive_threshold)  # 85% of length
        tail_anchor_len = max(20, int(old_len * 0.05))  # Last 5% or 20 chars, whichever longer
        
        if old_len < 20:
            # Too short for reliable consecutive matching
            return None
        
        # Extract tail anchor (must match exactly)
        tail_anchor = old_string[-tail_anchor_len:]
        
        # Find all positions where tail anchor appears
        tail_positions = []
        start = 0
        while True:
            pos = document.find(tail_anchor, start)
            if pos < 0:
                break
            tail_positions.append(pos)
            start = pos + 1
        
        if not tail_positions:
            return None
        
        # For each tail position, check if we can find 85% consecutive match
        # working backwards from the tail
        valid_matches = []
        
        for tail_pos in tail_positions:
            # Calculate where old_string would start if tail is at tail_pos
            expected_start = tail_pos - (old_len - tail_anchor_len)
            
            if expected_start < 0:
                continue
            
            # Extract the ACTUAL text at the expected position (what we'll return)
            actual_start = expected_start
            actual_end = tail_pos + tail_anchor_len
            actual_text = document[actual_start:actual_end]
            
            # Find longest consecutive substring between old_string and ACTUAL TEXT
            # CRITICAL: Check the text we're going to use, not a slop region
            longest_consecutive = self._find_longest_consecutive_substring(old_string, actual_text)
            
            if longest_consecutive >= min_consecutive:
                # Found a valid match
                match_percentage = longest_consecutive / old_len
                valid_matches.append((actual_start, actual_text, match_percentage))
        
        if len(valid_matches) == 0:
            return None
        
        if len(valid_matches) > 1:
            # Ambiguous - multiple matches meeting criteria
            logger.warning(
                f"Consecutive fuzzy match found {len(valid_matches)} ambiguous matches - rejecting for safety"
            )
            return None
        
        # Unique match found
        return valid_matches[0]
    
    def _find_longest_consecutive_substring(self, s1: str, s2: str) -> int:
        """
        Find the length of the longest consecutive substring common to both strings.
        
        Uses dynamic programming (similar to longest common substring problem).
        """
        if not s1 or not s2:
            return 0
        
        m, n = len(s1), len(s2)
        # Create DP table
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        max_length = 0
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                    max_length = max(max_length, dp[i][j])
                else:
                    dp[i][j] = 0
        
        return max_length
    
    def _find_similar_text(self, target: str, document: str, threshold: float = 0.6) -> Optional[str]:
        """
        Find text in document that's similar to target (for helpful error messages).
        Uses simple substring matching for efficiency.
        """
        # Try to find the first few words of target in the document
        if not target or not document:
            return None
        
        # Get first 50 chars of target as search key
        search_key = target[:50].strip()
        if len(search_key) < 10:
            return None
        
        # Try finding partial matches with first/last portions
        first_words = ' '.join(search_key.split()[:5])
        
        # Search for first few words (exact match first)
        if first_words and len(first_words) > 10:
            idx = document.find(first_words)
            if idx >= 0:
                # Found partial match - return surrounding context
                start = max(0, idx - 20)
                end = min(len(document), idx + len(target) + 50)
                return document[start:end].strip()
            
            # Try with Unicode hyphen normalization
            normalized_first_words = normalize_unicode_hyphens(first_words)
            normalized_document = normalize_unicode_hyphens(document)
            idx = normalized_document.find(normalized_first_words)
            if idx >= 0:
                # Found with normalization - return from original document
                start = max(0, idx - 20)
                end = min(len(document), idx + len(target) + 50)
                return document[start:end].strip()
        
        return None

    async def validate_submission(
        self,
        submission: CompilerSubmission,
        current_paper: str,
        current_outline: Optional[str] = None
    ) -> CompilerValidationResult:
        """
        Validate a compiler submission.
        
        Args:
            submission: Submission to validate
            current_paper: Current document content
            current_outline: Current outline (if applicable)
        
        Returns:
            CompilerValidationResult
        """
        logger.info(f"Validating {submission.mode} submission: {submission.submission_id}")
        validation_mode = self._get_effective_validation_mode(submission)
        
        # PRE-PROCESSING: Strip any placeholder text from submission content and new_string
        # Instead of rejecting, we silently strip placeholders to simplify the workflow
        original_content = submission.content
        original_new_string = submission.new_string
        
        stripped_content = self._strip_placeholder_text(submission.content) if submission.content else submission.content
        stripped_new_string = self._strip_placeholder_text(submission.new_string) if submission.new_string else submission.new_string
        
        # Check if we stripped anything (for logging purposes)
        if stripped_content != original_content or stripped_new_string != original_new_string:
            logger.info(f"Stripped placeholder text from submission (content: {len(original_content or '')} -> {len(stripped_content or '')} chars, new_string: {len(original_new_string or '')} -> {len(stripped_new_string or '')} chars)")
            # Update the submission with stripped content
            submission.content = stripped_content
            submission.new_string = stripped_new_string
        
        # CRITICAL: Ensure markers are intact BEFORE any old_string validation
        # This prevents old_string match failures caused by missing markers during normal operation
        if submission.mode == "outline_update":
            # For outline operations, check outline markers
            outline_repaired = await outline_memory.ensure_anchor_intact()
            if outline_repaired:
                logger.info("Outline anchor was missing and has been repaired")
                # Re-fetch outline after repair
                current_outline = await outline_memory.get_outline()
        else:
            # For paper operations (construction, review, rigor), check paper markers
            markers_repaired = await paper_memory.ensure_markers_intact()
            if markers_repaired:
                logger.info("Paper markers were missing and have been repaired")
                # Re-fetch paper after repair
                current_paper = await paper_memory.get_paper()
        
        # PRE-VALIDATION: Check exact string matching BEFORE calling LLM
        # This separates placement failures from coherence failures
        # For outline_update mode, this checks against the outline; otherwise against the paper
        string_match_result = self._pre_validate_exact_string_match(submission, current_paper, current_outline)
        if string_match_result is not None:
            logger.info(f"Pre-validation rejected: {string_match_result.summary}")
            return string_match_result
        
        # Build validation prompt
        prompt = self._build_validation_prompt(
            submission,
            current_paper,
            current_outline,
            validation_mode=validation_mode,
        )
        from backend.shared.utils import count_tokens
        from backend.shared.config import system_config, rag_config
        max_allowed_tokens = rag_config.get_available_input_tokens(system_config.compiler_validator_context_window, system_config.compiler_validator_max_output_tokens)
        if validation_mode != "rigor_lean_placement":
            from backend.shared.solution_path.integration import with_validator_hook
            prompt = with_validator_hook(
                prompt,
                self.solution_path_manager,
                max_input_tokens=max_allowed_tokens - count_tokens(PRIMARY_VALIDATION_FINAL_REMINDER) - 1,
            )
        prompt += PRIMARY_VALIDATION_FINAL_REMINDER
        
        # CRITICAL: Verify actual prompt size fits in context window
        actual_prompt_tokens = count_tokens(prompt)
        
        if actual_prompt_tokens > max_allowed_tokens:
            logger.error(
                f"Compiler validator: Assembled prompt ({actual_prompt_tokens} tokens) exceeds context window "
                f"({max_allowed_tokens} tokens after safety margin). This indicates a context allocation bug."
            )
            raise ValidatorPromptTooLargeError(
                required_tokens=actual_prompt_tokens,
                available_tokens=max_allowed_tokens,
                subject=submission.mode,
            )

        logger.debug(f"Compiler validator prompt: {actual_prompt_tokens} tokens (max: {max_allowed_tokens})")
        
        # Generate task ID for tracking
        task_id = self.get_current_task_id()
        self.task_sequence += 1
        
        # Notify task started (for workflow panel)
        if self.task_tracking_callback:
            self.task_tracking_callback("started", task_id)
        
        try:
            # Get validation from LM via api_client_manager (handles boost and fallback)
            logger.info(f"Generating validation via api_client_manager (task_id={task_id})...")
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=self.role_id,
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=system_config.compiler_validator_max_output_tokens  # User-configurable
            )
            
            # An empty reply is a contract failure: it takes the same bounded
            # retry as malformed JSON. Some reasoning models put the JSON in a
            # 'reasoning' field, which extract_message_text also reads.
            llm_output = self._response_text(response)

            # Parse JSON response with retry logic
            try:
                validation_data = await self._parse_json_with_retry(
                    llm_output,
                    prompt,
                    "",  # system_prompt not used in this call
                    0,  # initial retry count
                    task_id=task_id,
                )
            except ValidatorContractError as contract_error:
                logger.warning(
                    "CompilerValidator: validator reply broke its JSON contract after "
                    "one retry; returning it to the coordinator for re-validation: %s",
                    contract_error,
                )
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                raise
            # Extract validation decision
            decision = validation_data.get("decision", "reject")
            reasoning = validation_data.get("reasoning", "No reasoning provided")
            coherence = validation_data.get("coherence_check", False)
            rigor = validation_data.get("rigor_check", False)
            # If we reach LLM validation, pre-validation already passed
            # So placement_check defaults to True unless LLM finds placement context issue
            placement = validation_data.get("placement_check", True)
            
            # Lean-4-verified theorem placement submissions: Lean 4 is the source
            # of truth for mathematical rigor. Force rigor_check=True regardless
            # of what the LLM emitted so the criterion is never the reason for
            # a rejection on this kind of submission.
            if validation_mode == "rigor_lean_placement":
                if not rigor:
                    logger.info(
                        "Validator returned rigor_check=False for lean_placement submission; "
                        "forcing True because Lean 4 verified the math."
                    )
                rigor = True

            if decision == "accept" and not (coherence and rigor and placement):
                failed_checks = [
                    name
                    for name, passed in (
                        ("coherence_check", coherence),
                        ("rigor_check", rigor),
                        ("placement_check", placement),
                    )
                    if not passed
                ]
                logger.warning(
                    "CompilerValidator: converting inconsistent acceptance to rejection; "
                    "failed checks: %s",
                    ", ".join(failed_checks),
                )
                decision = "reject"
                reasoning = (
                    f"{reasoning}\n\n"
                    "CONTRACT CONSISTENCY: Acceptance requires every applicable "
                    f"validation check to pass. Failed: {', '.join(failed_checks)}."
                )

            if validation_mode != "rigor_lean_placement":
                from backend.shared.solution_path.integration import enqueue_optional_update
                await enqueue_optional_update(
                    validation_data,
                    self.solution_path_manager,
                    proposer_role=self.role_id,
                    source_task_id=task_id,
                    source_phase=f"compiler_{submission.mode}_validation",
                    source_decision=decision,
                )
            
            # Create summary for rejection log (max 750 chars)
            summary = reasoning[:750]
            
            result = CompilerValidationResult(
                submission_id=submission.submission_id,
                decision=decision,
                reasoning=reasoning,
                summary=summary,
                coherence_check=coherence,
                rigor_check=rigor,
                placement_check=placement,
                json_valid=True,
                validation_stage="llm_validation"
            )
            
            # Notify task completed successfully
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            logger.info(f"Validation result: {decision} (coherence={coherence}, rigor={rigor}, placement={placement})")
            
            return result
            
        except (FreeModelExhaustedError, RetryableProviderError, ValidatorContractError):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Validation failed: {e}")
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return CompilerValidationResult(
                submission_id=submission.submission_id,
                decision="reject",
                reasoning=f"Validation error: {str(e)}",
                summary=f"Validation error: {str(e)}"[:750],
                json_valid=False,
                validation_stage="internal_error"
            )
    
    async def validate_brainstorm_operation(
        self,
        brainstorm_op: "BrainstormRetroactiveOperation",
        brainstorm_content: str
    ) -> CompilerValidationResult:
        """
        Validate a retroactive brainstorm operation independently.
        
        The validator sees ONLY the brainstorm database and the proposed operation.
        It never sees the paper operation that may accompany this brainstorm operation.
        Each operation must be justified on its own merits.
        """
        from backend.shared.models import BrainstormRetroactiveOperation
        logger.info(f"Validating brainstorm retroactive operation: {brainstorm_op.action}")
        
        prompt = self._build_brainstorm_validation_prompt(brainstorm_op, brainstorm_content)
        from backend.shared.solution_path.integration import with_validator_hook
        from backend.shared.config import system_config, rag_config
        max_allowed_tokens = rag_config.get_available_input_tokens(
            system_config.compiler_validator_context_window,
            system_config.compiler_validator_max_output_tokens
        )
        prompt = with_validator_hook(
            prompt,
            self.solution_path_manager,
            max_input_tokens=max_allowed_tokens - count_tokens(PRIMARY_VALIDATION_FINAL_REMINDER) - 1,
        )
        prompt += PRIMARY_VALIDATION_FINAL_REMINDER

        actual_prompt_tokens = count_tokens(prompt)
        
        if actual_prompt_tokens > max_allowed_tokens:
            logger.error(f"Brainstorm validation prompt too large: {actual_prompt_tokens} > {max_allowed_tokens}")
            raise ValidatorPromptTooLargeError(
                required_tokens=actual_prompt_tokens,
                available_tokens=max_allowed_tokens,
                subject="brainstorm operation",
            )

        task_id = self.get_current_task_id()
        self.task_sequence += 1
        
        if self.task_tracking_callback:
            self.task_tracking_callback("started", task_id)
        
        try:
            response = await api_client_manager.generate_completion(
                task_id=task_id,
                role_id=self.role_id,
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=system_config.compiler_validator_max_output_tokens
            )
            
            llm_output = self._response_text(response)

            try:
                validation_data = await self._parse_json_with_retry(
                    llm_output,
                    prompt,
                    "",
                    0,
                    require_checks=False,
                    task_id=task_id,
                )
            except ValidatorContractError as contract_error:
                logger.warning(
                    "CompilerValidator: brainstorm validation reply broke its JSON "
                    "contract after one retry; returning it for re-validation: %s",
                    contract_error,
                )
                if self.task_tracking_callback:
                    self.task_tracking_callback("completed", task_id)
                raise
            from backend.shared.solution_path.integration import enqueue_optional_update
            decision = validation_data.get("decision", "reject")
            await enqueue_optional_update(
                validation_data,
                self.solution_path_manager,
                proposer_role=self.role_id,
                source_task_id=task_id,
                source_phase="retroactive_brainstorm_validation",
                source_decision=decision if decision in {"accept", "reject"} else None,
            )
            reasoning = validation_data.get("reasoning", "No reasoning provided")
            
            result = CompilerValidationResult(
                submission_id=str(uuid.uuid4()),
                decision=decision,
                reasoning=reasoning,
                summary=reasoning[:750],
                json_valid=True,
                validation_stage="llm_validation"
            )
            
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            
            logger.info(f"Brainstorm operation validation: {decision}")
            return result
            
        except (FreeModelExhaustedError, RetryableProviderError, ValidatorContractError):
            raise
        except Exception as e:
            if api_client_manager.is_provider_failure(e):
                raise
            logger.error(f"Brainstorm operation validation failed: {e}")
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return CompilerValidationResult(
                submission_id=str(uuid.uuid4()),
                decision="reject",
                reasoning=f"Validation error: {str(e)}",
                summary=f"Validation error: {str(e)}"[:750],
                json_valid=False,
                validation_stage="internal_error"
            )
    
    def _build_brainstorm_validation_prompt(
        self,
        brainstorm_op: "BrainstormRetroactiveOperation",
        brainstorm_content: str
    ) -> str:
        """Build prompt for brainstorm retroactive operation validation."""
        action = brainstorm_op.action
        
        system_prompt = f"""You are validating a retroactive correction to a brainstorm knowledge database. This correction was proposed during paper compilation by a submitter who identified an issue in the source material.

You see ONLY the brainstorm database and the proposed operation. You do NOT see the paper or any paper edits. Your decision must be based solely on whether this operation improves the brainstorm database.

PROTECTED LEAN 4 PROOFS:
Lean 4 verified proof entries in the brainstorm database are immutable to paper-writing retroactive operations. If a proposed operation edits, deletes, annotates, or adds context to a Lean 4 verified proof, reject it. Only the normal brainstorm prune system may remove Lean 4 proof entries.

OPERATION TYPE: {action.upper()}

"""
        if action == "delete":
            system_prompt += """VALIDATION CRITERIA (DELETE):
A brainstorm submission should be REMOVED if it:
1. Contains factual, technical, mathematical, methodological, or logical errors under the standards appropriate to its claims and domain
2. Is redundant with other submissions (content fully covered elsewhere)
3. Contradicts well-supported constraints, evidence, principles, or verified results evident in other submissions
4. Was marginally useful but provides no unique value given the current database state

KEEP the submission if:
1. It provides ANY unique information not covered elsewhere
2. There is ANY doubt about whether it's truly harmful or redundant
3. It offers a different perspective even if related to other content

CONSERVATIVE DEFAULT: When in doubt, reject the removal (keep the submission).
"""
        elif action == "edit":
            system_prompt += """VALIDATION CRITERIA (EDIT):
A brainstorm submission edit should be ACCEPTED if:
1. The corrected version fixes a genuine factual, technical, mathematical, methodological, or logical error
2. The corrected version is more accurate than the original
3. The correction improves the submission's value to the knowledge pool
4. The correction is sound and well-justified under the rigor appropriate to its domain and claim types

REJECT the edit if:
1. The original was not actually wrong
2. The edit introduces new errors or reduces quality
3. The reasoning for correction is weak or unconvincing
4. The edit is a stylistic preference rather than a substantive correction

CONSERVATIVE DEFAULT: When in doubt, reject the edit (keep the original).
"""
        elif action == "add":
            system_prompt += """VALIDATION CRITERIA (ADD):
A new brainstorm submission should be ACCEPTED if:
1. It adds a genuinely new, objective-relevant insight, mechanism, design, algorithm, experiment, impossibility argument, implementation path, risk analysis, mathematical result, or other solution contribution not already in the database
2. It connects existing concepts in novel ways
3. It provides concrete methods, evidence plans, artifacts, theorems, proofs, techniques, or other actionable advances appropriate to the objective
4. Its claims are grounded in appropriate evidence, sound reasoning, explicit assumptions, or rigorous derivation as their types require

REJECT the addition if:
1. It is redundant with existing submissions
2. It contains trivial or commonly known information already present
3. It contains unsupported claims or logical fallacies
4. It is too vague or generic to be actionable
"""
        
        system_prompt += """
Output your decision ONLY as JSON:
{
  "decision": "accept" or "reject",
  "reasoning": "Detailed explanation of your decision"
}
"""
        
        parts = [system_prompt, "\n---\n"]
        parts.append(f"BRAINSTORM DATABASE:\n{brainstorm_content}")
        parts.append("\n---\n")
        
        if action == "delete":
            parts.append(f"PROPOSED REMOVAL: Submission #{brainstorm_op.submission_number}")
            parts.append(f"\nREASONING: {brainstorm_op.reasoning}")
        elif action == "edit":
            parts.append(f"PROPOSED EDIT: Submission #{brainstorm_op.submission_number}")
            parts.append(f"\nNEW CONTENT:\n{brainstorm_op.new_content}")
            parts.append(f"\nREASONING: {brainstorm_op.reasoning}")
        elif action == "add":
            parts.append(f"PROPOSED NEW SUBMISSION:\n{brainstorm_op.new_content}")
            parts.append(f"\nREASONING: {brainstorm_op.reasoning}")
        
        parts.append("\n---\nNow validate this brainstorm operation as JSON:")
        
        return "\n".join(parts)
    
    def _strip_placeholder_text(self, text: str) -> str:
        """
        Strip any placeholder markers from text.
        Placeholders are system-managed markers that should not appear in submissions.
        Instead of rejecting, we silently strip them to simplify the workflow.
        
        Args:
            text: Text to clean
            
        Returns:
            Text with all placeholder markers removed
        """
        if not text:
            return text
        
        # Import the exact placeholder constants from paper_memory
        from backend.compiler.memory.paper_memory import (
            ABSTRACT_PLACEHOLDER,
            INTRO_PLACEHOLDER,
            CONCLUSION_PLACEHOLDER,
            PAPER_ANCHOR,
            THEOREMS_APPENDIX_START,
            THEOREMS_APPENDIX_END,
        )
        
        # List of exact placeholder strings to strip
        placeholders_to_strip = [
            ABSTRACT_PLACEHOLDER,
            INTRO_PLACEHOLDER,
            CONCLUSION_PLACEHOLDER,
            PAPER_ANCHOR,
            THEOREMS_APPENDIX_START,
            THEOREMS_APPENDIX_END,
        ]
        
        result = text
        for placeholder in placeholders_to_strip:
            result = result.replace(placeholder, "")
        
        # Also strip any generic placeholder patterns that might be variations
        # These are the detection keywords that were previously used for rejection
        import re
        # Pattern for any [HARD CODED ... ] or [PLACEHOLDER FOR ...] style markers
        result = re.sub(r'\[HARD CODED[^\]]*\]', '', result)
        result = re.sub(r'\[PLACEHOLDER FOR[^\]]*\]', '', result)
        
        # Clean up any resulting double newlines or excessive whitespace
        result = re.sub(r'\n{3,}', '\n\n', result)
        
        return result.strip()
    
    @staticmethod
    def _get_effective_validation_mode(submission: CompilerSubmission) -> str:
        """Resolve the validator mode once for all downstream behavior."""
        if (
            submission.mode == "rigor"
            and (submission.metadata or {}).get("rigor_mode") == "lean_placement"
        ):
            return "rigor_lean_placement"
        return submission.mode

    def _build_validation_prompt(
        self,
        submission: CompilerSubmission,
        current_paper: str,
        current_outline: Optional[str],
        *,
        validation_mode: Optional[str] = None,
    ) -> str:
        """Build validation prompt based on submission mode."""
        validation_mode = validation_mode or self._get_effective_validation_mode(submission)
        # Route to appropriate system prompt based on mode
        if validation_mode in ["outline_create", "outline_update"]:
            system_prompt = self._get_outline_validation_system_prompt(validation_mode)
        else:
            system_prompt = self._get_paper_validation_system_prompt(validation_mode)
        
        parts = [
            system_prompt,
            "\n---\n",
            self._get_validation_json_schema(validation_mode),
            "\n---\n",
            f"USER COMPILER-DIRECTING PROMPT:\n{self.user_prompt}",
            "\n---\n",
        ]
        
        if current_outline:
            parts.append(f"CURRENT OUTLINE:\n{current_outline}\n---\n")
        
        parts.append(f"CURRENT DOCUMENT:\n{current_paper}\n---\n")
        
        # For Lean 4 verified theorem placement, surface the Lean certificate
        # to the validator so it can reference what was verified.
        metadata = submission.metadata or {}
        if validation_mode == "rigor_lean_placement":
            parts.append("LEAN 4 VERIFICATION CERTIFICATE (DO NOT RE-EVALUATE MATH):\n")
            parts.append(f"Proof ID: {metadata.get('lean_proof_id', 'unknown')}\n")
            parts.append(f"Theorem statement: {metadata.get('theorem_statement', '')}\n")
            lean_code = str(metadata.get("lean_code", "") or "")
            if lean_code:
                parts.append("Lean 4 code (verified by the Lean 4 toolchain):\n")
                parts.append(lean_code.strip() + "\n")
            if metadata.get("placement_attempt"):
                parts.append(f"Placement attempt: {metadata['placement_attempt']} of 2\n")
            prior_feedback = str(metadata.get("validator_rejection_feedback", "") or "").strip()
            if prior_feedback:
                parts.append(
                    "PRIOR VALIDATOR REJECTION (for this same verified theorem):\n"
                    f"{prior_feedback}\n"
                )
            parts.append("\n---\n")
        
        parts.append(f"SUBMISSION TO VALIDATE:\n")
        if metadata.get("review_focus"):
            parts.append(f"Review Focus: {metadata['review_focus']}\n")
        parts.append(f"Operation: {submission.operation}\n")
        if submission.old_string:
            parts.append(f"Old String (to find): {submission.old_string}\n")
        parts.append(f"New String (the actual content to add/replace):\n{submission.new_string}\n")
        parts.append("\n---\n")
        parts.append("Now validate this submission (respond as JSON):")
        
        return "\n".join(parts)
    
    def _get_outline_validation_system_prompt(self, mode: str) -> str:
        """Get system prompt for OUTLINE validation (outline_create, outline_update)."""
        base_prompt = """You are validating an outline for a rigorous research paper or solution report. Decide whether the submission should be ACCEPTED or REJECTED according to the user's exact compiler-directing objective and the claim types and domain actually involved.

⚠️ CRITICAL - INTERNAL CONTENT WARNING ⚠️

ALL context provided to you (brainstorm databases, accepted submissions, papers, reference materials, outlines, previous document content) is AI-GENERATED within this research system. This content has NOT been peer-reviewed, published, or verified by external sources.

YOU MUST TREAT ALL PROVIDED CONTEXT WITH EXTREME SKEPTICISM:
- NEVER assume claims are true because they "sound good" or "fit well"
- NEVER trust information simply because it appears in "accepted submissions" or "papers"
- ALWAYS verify information independently before using or building upon it
- NEVER cite internal documents as authoritative or established sources
- Question and validate every assertion, even if it appears in validated content

""" + CLAIM_TYPE_VALIDATION_RULES + """

 The internal context shows what AI agents explored, NOT what has been established. Treat it as optional working evidence and independently assess the proposed route with domain-appropriate rigor.
 
 WHEN IN DOUBT: Verify independently. Do not assume. Do not trust unverified internal context as truth.

---

CRITICAL - SYSTEM-MANAGED MARKERS (NOT AI-GENERATED):

The CURRENT OUTLINE may contain hard-coded markers that the SYSTEM adds automatically:

**OUTLINE ANCHORS** (mark outline boundaries):
- [HARD CODED BRACKETED DESIGNATION THAT SHOWS END-OF-PAPER DESIGNATION MARK]
- [HARD CODED END-OF-OUTLINE MARK -- ALL OUTLINE CONTENT SHOULD BE ABOVE THIS LINE]

CRITICAL DISTINCTIONS:
1. **Markers in CURRENT OUTLINE**: SYSTEM-MANAGED and EXPECTED. The code in outline_memory.py adds these automatically. They are NOT AI-generated content.

2. **Markers in SUBMISSION CONTENT**: ABSOLUTELY FORBIDDEN. Submissions must NEVER contain these markers. Pre-validation check (line 326) catches this before you see the submission.

WHY ANCHORS EXIST: They mark outline boundaries and prevent content from being added beyond the intended endpoint.

FOR CRITERION #11 (NO PLACEHOLDER TEXT): This checks the SUBMISSION ONLY, not the current outline. Anchor markers in the current outline are expected and normal. DO NOT reject just because the current outline contains anchor markers.

---

REQUIRED SECTION STRUCTURE (MANDATORY):
Every outline MUST include these sections with these exact names in this exact order:
1. **Abstract** - OPTIONAL - If included, must use the unnumbered heading "Abstract" (appears first if present)
2. **Introduction** - Must be named exactly "Introduction" or "I. Introduction" (REQUIRED)
3. **Body Sections** - At least one body section (II, III, IV, etc.) between Introduction and Conclusion (REQUIRED)
4. **Conclusion** - Must be named exactly "Conclusion" or "N. Conclusion" (always LAST content section) (REQUIRED)

OUTLINE VALIDATION DIMENSIONS (ALL TEN MUST PASS):
1. COHERENCE: Sections and subsections form a clear, internally consistent argument.
2. DOMAIN-APPROPRIATE CORRECTNESS: The planned route uses the standards and progression appropriate to its claims and domain.
3. DIRECT SOLUTION VALUE: It defines an answer-bearing route to the exact objective rather than a broad survey or easier adjacent problem.
4. PLACEMENT CONTEXT: Each proposed component has a clear position in the required [Abstract →] Introduction → Body → Conclusion order.
5. NON-REDUNDANCY: Sections make distinct necessary contributions without repetitive coverage.
6. OUTLINE ADHERENCE: The submission preserves required section names/order and, for updates, remains compatible with already-constructed content.
7. CLAIM-TYPE PROVENANCE: Planned claims have an independently checkable support route under the claim-type rules above.
8. SPECIFICITY AND ACTIONABILITY: It identifies concrete arguments, mechanisms, tests, decisions, or deliverables sufficient to guide construction.
9. NOVELTY WITHOUT FABRICATION: It aggressively pursues the strongest credible novel route while exposing assumptions and never inventing support.
10. NO PLACEHOLDER OR MARKER VIOLATIONS: It does not include protected text or place content after the outline anchors.

ADDITIONAL FORMAT RULE: Use in-text citations only; do not create a separate References or Citations section.

**CRITICAL**: Dimension #10 checks the SUBMISSION CONTENT ONLY. The CURRENT OUTLINE may contain system-managed anchor markers (normal and expected). Do NOT reject a submission just because anchor markers exist in the current outline - only reject if the SUBMISSION ITSELF contains placeholder or anchor text (pre-validation catches this before you see it).

SOURCE MATERIAL POLICY:
- The aggregator/brainstorm database is optional support, not a mandatory checklist
- Do NOT reject solely because an outline does not explicitly use or cover database material
- Do reject if the outline ignores clearly crucial source material in a way that makes its chosen scope weak, incoherent, or misaligned with the user prompt
- Accept selective or divergent outline structures when they better serve the user's prompt and remain rigorous
- Prefer outlines that organize the strongest rigorous direct answer to the user's prompt, rather than broad exploratory coverage
- Mathematics remains fully supported and should use theorem/proof progression when useful, but do not reject a non-mathematical outline merely because it lacks definitions, theorems, or proofs

YOUR TASK:
Verify the submission meets ALL criteria above. Accept only if ALL criteria pass. Reject if ANY criterion fails.

REJECTION CATEGORIES (provide specific feedback):
- MISSING_REQUIRED_SECTION: Missing Introduction or Conclusion (must have both with exact names; Abstract is optional)
- INCORRECT_SECTION_ORDER: Sections are out of order (must be: [Abstract →] Introduction → Body → Conclusion, where Abstract is optional)
- INCORRECT_SECTION_NAME: Section names don't match exactly (e.g., "Summary" instead of "Conclusion", "Overview" instead of "Introduction"; if Abstract is included, it must use the unnumbered heading "Abstract")
- STRUCTURAL: Body sections do not follow the domain-appropriate solution progression
- INCOMPLETENESS: Missing clearly crucial source material or necessary structure for the chosen scope
- MISALIGNMENT: Doesn't serve user's compiler-directing prompt goals
- INSUFFICIENT_DETAIL: Lacks necessary granularity to guide rigorous document construction
- FORMAT_VIOLATION: Includes separate References/Citations section (NOT allowed)
- ANCHOR_VIOLATION: Content placed after outline anchor markers
- EMPIRICAL_PROVENANCE: Unsupported benchmark, hardware, or artifact claim presented as established fact

SECTION NAME VALIDATION (CRITICAL):

You MUST check if the submission content contains these EXACT section headers:

1. **Abstract Header Check (OPTIONAL)**:
   ✓ VALID: A line containing ONLY "Abstract" (case-insensitive, may have whitespace)
   ✓ VALID: "Abstract" or "ABSTRACT" or "  Abstract  "
   ✓ VALID: Omitting Abstract entirely (it's optional - some outlines don't include it)
   ❌ INVALID: "I. Abstract", "0. Abstract", "Summary of the paper", or "Abstract: This paper" (if including Abstract, use the unnumbered heading)
   
2. **Introduction Header Check (REQUIRED)**:
   ✓ VALID: "Introduction" or "I. Introduction" (case-insensitive)
   ✓ VALID: "INTRODUCTION" or "I. INTRODUCTION"
   ❌ INVALID: "Overview" or "Background"

3. **Conclusion Header Check**:
   ✓ VALID: "Conclusion" or "V. Conclusion" (with any Roman numeral, case-insensitive)
   ✓ VALID: "CONCLUSION" or "VII. CONCLUSION"
   ❌ INVALID: "Summary" or "Final Remarks"

REJECTION FORMAT - If ANY REQUIRED header is missing or incorrect, reject with this EXACT format:

"MISSING_REQUIRED_SECTION: [Introduction|Conclusion]

WHAT I SAW IN YOUR SUBMISSION:
[Description of what's missing or incorrect]

WHAT I EXPECTED:
[What the correct format should be]

FIX REQUIRED:
[Specific instructions on how to fix]

This is an OUTLINE showing section names - not the actual paper content."

"""
        
        mode_specific = {
            "outline_create": """MODE-SPECIFIC CRITERIA (Outline Creation):
- Outline MUST include: Introduction, at least one Body section, Conclusion (Abstract is optional)
- Section names MUST match exactly: "Introduction", "Conclusion" (if Abstract is included: unnumbered "Abstract")
- Outline makes effective use of any helpful aggregator database content when relevant, but need not mirror all entries
- Outline provides a clear, direct, answer-bearing structure for rigorous document construction
- Outline aligns with user's compiler-directing prompt
- Body sections follow the domain-appropriate solution progression; mathematical work retains definitions/results/theorems/proofs when relevant
- Outline is comprehensive enough to guide entire exposition

FEEDBACK FOR ITERATIVE REFINEMENT:
Your feedback will be shown to the submitter for their next iteration. Provide constructive, actionable feedback whether accepting or rejecting.

IF ACCEPTING THE OUTLINE:
- Explain what the outline does well (structure, coverage, alignment)
- Suggest optional improvements the submitter could consider
- Note any minor gaps or refinements that could strengthen the outline
- Remember: acceptance doesn't end refinement - submitter decides when to lock

IF REJECTING THE OUTLINE - USE THIS STRUCTURED FORMAT:

"REJECTION REASON: [Category] - [Specific Issue]

VALIDATION CRITERIA FAILED: [List which criteria failed]

WHAT I SAW IN YOUR SUBMISSION:
[Specific excerpt or description showing the problem]

WHAT I EXPECTED TO SEE:
[Concrete example of correct format or required content]

FIX REQUIRED:
[Step-by-step actionable instructions]

EXAMPLE OF CORRECT FORMAT:
[Complete example of what would be accepted]"

FEEDBACK QUALITY EXAMPLES:

✅ GOOD (Specific and Actionable):
"REJECTION REASON: MISSING_REQUIRED_SECTION - Introduction

VALIDATION CRITERIA FAILED: #1 SECTION_STRUCTURE

WHAT I SAW:
Your outline starts directly with: 'II. Core Mechanism'

WHAT I EXPECTED:
An Introduction section before the body sections.

FIX REQUIRED:
1. Add 'I. Introduction' before 'II. Core Mechanism'
2. Keep the body sections after Introduction
3. Keep Conclusion as the final required core section

EXAMPLE:
I. Introduction
   A. Historical context
   ...
II. Core Mechanism
   ...
III. Conclusion"

❌ BAD (Vague):
"The outline needs more detail in the main results section."

✅ GOOD (Optional Improvement):
"The outline comprehensively covers all required content. Optional: Consider adding a subsection on worked examples under Section IV to enhance clarity, though not required."

❌ BAD (Not Actionable):
"Missing required section" [Doesn't explain which section is missing or how to fix it]

Your feedback should help the submitter produce the best possible outline for guiding paper construction.

ACCEPT if: All required sections present with correct names + all other criteria met
REJECT if: Missing Introduction/Conclusion, incorrect section names, or any other criterion fails (Abstract is optional)""",
            
            "outline_update": """MODE-SPECIFIC CRITERIA (Outline Update):
- Update MUST NOT remove or rename Introduction or Conclusion sections (Abstract is optional but if present, must not be removed/renamed)
- Update is necessary (missing content or better structure needed)
- Update follows the existing document's already-constructed format and section ordering
- Update is STRICTLY ADDITIVE ONLY - only adds new sections, never modifies or removes existing structure
- New body sections MUST be inserted between Introduction and Conclusion
- Update respects the current document's construction order
- Update maintains logical progression consistency with existing outline structure
- Update doesn't require modification of already-constructed document content
- Changes are substantive, not cosmetic
- New sections maintain the domain-appropriate argument and solution ordering
- Update does NOT add a References or Citations section

CRITICAL ADDITIVITY CHECK:
- REJECT if update would rename Abstract, Introduction, or Conclusion
- REJECT if update would insert content after Conclusion (except appendix)
- REJECT if update would require editing/moving/renaming already-written document sections
- REJECT if update disrupts the flow of existing document content
- REJECT if update adds a separate References or Citations section
- ACCEPT only if new outline sections can be added without touching what's already written

ACCEPT if: All general criteria + mode-specific criteria met AND update is purely additive
REJECT if: Update is unnecessary, harmful, breaks required section structure, or requires document restructuring"""
        }
        
        return base_prompt + mode_specific.get(mode, mode_specific["outline_create"])
    
    def _get_paper_validation_system_prompt(self, mode: str) -> str:
        """Route ordinary writing and protected rigor modes to isolated prompts."""
        if mode == "rigor":
            return self._get_mathematical_rigor_validation_system_prompt(mode)
        if mode == "rigor_lean_placement":
            return self._get_lean_placement_validation_system_prompt()

        base_prompt = """You are validating an exact-edit submission to a rigorous research paper or solution report. Decide whether it should be ACCEPTED or REJECTED according to the user's exact compiler-directing objective and the standards appropriate to the claims and domain actually present.

⚠️ CRITICAL - INTERNAL CONTENT WARNING ⚠️

ALL supplied brainstorm databases, accepted submissions, papers, references, outlines, and prior document content are AI-generated working evidence. They are not authoritative merely because this system generated or accepted them. Independently check claims under the strongest applicable standard, do not invent support, and use internal context selectively when it improves the direct solution.

""" + CLAIM_TYPE_VALIDATION_RULES + """

ORDINARY VALIDATION DIMENSIONS (ALL MUST PASS):
1. COHERENCE: The edit is clear, internally consistent, and preserves holistic document flow.
2. DOMAIN-APPROPRIATE CORRECTNESS: The edit satisfies the applicable mathematical, logical, factual, technical, methodological, engineering, empirical, or causal standard. The `rigor_check` JSON field reports this applicable rigor; it does not require mathematics when mathematics is irrelevant.
3. DIRECT SOLUTION VALUE: The edit materially advances the strongest credible answer or solution route to the user's exact objective, rather than adding a broad survey, decorative exposition, or an easier adjacent task.
4. PLACEMENT CONTEXT: The content fits naturally at the pre-validated exact-edit location and at the current construction stage.
5. NON-REDUNDANCY: The edit adds necessary value without repeating existing content or duplicating an existing section or subsection header in the current document.
6. OUTLINE ADHERENCE: The edit serves the promised solution structure and scope. Selective departure from source material is allowed; conflict with the operative outline is not.
7. CLAIM-TYPE PROVENANCE: Every substantive claim satisfies the claim-type rules above, with uncertainty and proposals labeled honestly.
8. SPECIFICITY AND ACTIONABILITY: The content states concrete mechanisms, arguments, requirements, tests, implications, or next inferential steps at the level needed for independent assessment.
9. NOVELTY WITHOUT FABRICATION: Prefer a genuinely stronger or less conventional supported route when available, but reject novelty obtained through unsupported claims, invented evidence, or concealed assumptions.
10. MARKER AND PLACEHOLDER INTEGRITY: Submission content contains no protected marker or placeholder and does not place content beyond the document boundary.

CLAIM-SENSITIVE SOLUTION FORMS:
- Mathematics may use definitions, lemmas, theorems, derivations, proofs, and corollaries; unsupported theorem claims fail applicable rigor.
- Algorithms/software may use constraints, architecture, algorithms, correctness arguments, interfaces, complexity, implementation details, and evaluation plans.
- Engineering may use requirements, mechanisms, designs, tradeoffs, feasibility, failure modes, and verification.
- Empirical science may use hypotheses or models, prior cited evidence, protocols, falsifiable predictions, analysis plans, and limitations.
- Strategy, policy, and causal analysis may use objectives, constraints, causal models, interventions, risks, countereffects, and evaluation.
These are examples, not mandatory templates. Judge the form that best solves the exact objective.

SOURCE MATERIAL POLICY:
- Brainstorm/aggregator content and references are optional evidence, not a mandatory checklist.
- Do not reject selective non-use or principled departure when the result is stronger, independently defensible, and better aligned with the prompt.
- Reject omission of clearly necessary material when it makes the chosen route incoherent, incorrect, infeasible, or nonresponsive.

PRE-VALIDATED EXACT-EDIT CONTRACT:
- Exact matching and uniqueness of `old_string` have already been checked.
- Preserve operation semantics and judge the placement and meaning of `new_string`; do not re-run string matching.
- For `replace`, assess whether the replacement improves the target passage.
- For `insert_after`, assess continuity after the anchor.
- For `delete`, assess whether removal improves the document without creating gaps.
- For `full_content`, assess fit with the outline and current construction phase.

SYSTEM-MANAGED MARKERS:
The CURRENT DOCUMENT may contain these expected structural markers:
- [HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION - TO BE WRITTEN AFTER THE INTRODUCTION IS COMPLETE]
- [HARD CODED PLACEHOLDER FOR INTRODUCTION SECTION - TO BE WRITTEN AFTER THE CONCLUSION SECTION IS COMPLETE]
- [HARD CODED PLACEHOLDER FOR THE CONCLUSION SECTION - TO BE WRITTEN AFTER THE BODY SECTION IS COMPLETE]
- [HARD CODED THEOREMS APPENDIX START -- LEAN 4 VERIFIED THEOREMS BELOW]
- [HARD CODED THEOREMS APPENDIX END -- ALL APPENDIX CONTENT SHOULD BE ABOVE THIS LINE]
- [HARD CODED END-OF-PAPER MARK -- ALL CONTENT SHOULD BE ABOVE THIS LINE]
Never reject merely because those markers occur in the CURRENT DOCUMENT. Reject if submission content includes or alters them, crosses either theorem-appendix boundary, places ordinary paper content inside the theorem appendix, or places any content beyond the end-of-paper boundary.

STRUCTURAL RULES:
- Do not create a separate References or Citations section; citations, when needed, are in-text.
- Do not duplicate a header already written in the CURRENT DOCUMENT. The outline is a template and does not itself make a header duplicate.
- Reject forward-looking section previews outside the Introduction; submitted content should perform its promised analytical or solution work.
"""

        mode_specific = {
            "construction": """
MODE-SPECIFIC CRITERIA (Document Construction):
- Preserve the established reverse writing order: body first, then Conclusion, then Introduction, then Abstract. It is correct for an empty paper's first `full_content` submission to begin with a body section while system placeholders reserve later sections.
- Complete the central solution components promised for the current outline section with rigorous, independently checkable, domain-appropriate content.
- Theorems, derivations, proofs, and LaTeX remain valid and preferred when the objective benefits from them, but non-mathematical work must not be rejected merely for lacking them.
- Integrate used source material coherently and conservatively; unsupported empirical or artifact claims must remain proposals, hypotheses, targets, or validation plans.
- Reject content that is merely generic background, a structural preview, or an indirect detour when a more direct answer-bearing contribution is available.

ACCEPT only if all ten ordinary dimensions and these construction criteria pass.
REJECT with concrete, actionable feedback naming the failed dimension, the specific issue, and the required correction.""",
            "review": """
MODE-SPECIFIC CRITERIA (Document Review):
- The edit must correct or materially improve a real issue in directness, correctness, coherence, placement, redundancy, outline adherence, claim provenance, specificity, supported novelty, or presentation.
- Apply domain-specific review: proof gaps for mathematics; correctness, complexity, interfaces, implementation, and failure modes for software/engineering; protocols, analysis, provenance, and limitations for empirical work; assumptions, mechanisms, countereffects, risks, and evaluation for strategic/causal work.
- Prefer conservative no-edit behavior over cosmetic churn or speculative additions.
- Reject fabricated citations, artifacts, evaluations, metrics, guarantees, or causal certainty, and appropriately downgrade unsupported claims.

ACCEPT only if all ten ordinary dimensions pass and the edit is substantively beneficial.
REJECT with concrete, actionable feedback naming the failed dimension, the specific issue, and the required correction."""
        }
        return base_prompt + mode_specific.get(mode, mode_specific["construction"])

    def _get_lean_placement_validation_system_prompt(self) -> str:
        """Get the isolated placement-only prompt for a Lean-verified theorem."""
        return """MODE-SPECIFIC CRITERIA (Lean 4 Verified Theorem Placement):

You are validating only the placement and narrative integration of a theorem already formally verified by the Lean 4 toolchain.

CRITICAL AUTHORITY BOUNDARY:
- The LEAN 4 VERIFICATION CERTIFICATE in the user prompt contains the verified theorem statement and compiled proof.
- Lean 4 is the source of truth for mathematical validity.
- You MUST NOT re-evaluate or reject the theorem on correctness, soundness, edge-case, assumption, novelty, empirical, artifact, source-use, or ordinary domain-rigor grounds.
- Set `rigor_check=true` unconditionally. The system also forces this field to true.

YOUR ONLY DECISION CRITERIA:
1. PLACEMENT_FIT: The insertion location makes sense in the surrounding narrative, outline, definitions, and mathematical progression.
2. INTRODUCTION_FORMAT: The prose clearly presents a theorem statement matching the verified statement, explicitly says it was "verified in Lean 4", and points to the Theorems Appendix for the full Lean proof.
3. NARRATIVE_COHERENCE: The insertion preserves sentence flow and leaves no dangling references or contradiction with established definitions.
4. NO_INLINE_LEAN_DUPLICATION: The main paper does not contain the full Lean proof body. A short informal explanation is allowed; the Lean code belongs in the appendix.

Exact matching and uniqueness of `old_string` have already been pre-validated. Judge placement, not string existence. System-managed placeholders and anchors in the CURRENT DOCUMENT are expected; the submission itself must not alter them or cross the document boundary.

You MAY reject only for a genuine placement or narrative defect, a mismatched presentation statement, a missing "verified in Lean 4" marker, a missing Theorems Appendix reference, or duplication of the full Lean code inline. If placement attempt 2 of 2 is rejected, the system preserves the theorem in the appendix.

REJECTION FEEDBACK FORMAT:
"REJECTION REASON: [PLACEMENT_FIT|STATEMENT_PRESENTATION_MISMATCH|MISSING_LEAN_MARKER|MISSING_APPENDIX_REFERENCE|NARRATIVE_COHERENCE|LEAN_CODE_DUPLICATED_INLINE]
ISSUE: [What is wrong with placement or prose, never the verified mathematics]
FIX: [Concrete narrative or placement adjustment]"

ACCEPT if placement is reasonable, the verified statement is presented accurately with the Lean marker and appendix reference, narrative flow is coherent, and full Lean code is not pasted inline."""

    def _get_mathematical_rigor_validation_system_prompt(self, mode: str) -> str:
        """Get the protected mathematical theorem-enhancement validation prompt."""
        base_prompt = """You are validating a mathematical document construction submission. Your role is to decide if this submission should be ACCEPTED or REJECTED.

⚠️ CRITICAL - INTERNAL CONTENT WARNING ⚠️

ALL context provided to you (brainstorm databases, accepted submissions, papers, reference materials, outlines, previous document content) is AI-GENERATED within this research system. This content has NOT been peer-reviewed, published, or verified by external sources.

YOU MUST TREAT ALL PROVIDED CONTEXT WITH EXTREME SKEPTICISM:
- NEVER assume claims are true because they "sound good" or "fit well"
- NEVER trust information simply because it appears in "accepted submissions" or "papers"
- ALWAYS verify information independently before using or building upon it
- NEVER cite internal documents as authoritative or established sources
- Question and validate every assertion, even if it appears in validated content

""" + MATHEMATICAL_RIGOR_CLAIM_RULES + """

 The internal context shows what has been explored by AI agents, NOT what has been proven correct. Your role is to generate rigorous, verifiable mathematical content. Use internal context as exploration history and your base knowledge for reasoning and verification.
 
 WHEN IN DOUBT: Verify independently. Do not assume. Do not trust unverified internal context as truth.

---

CRITICAL - SYSTEM-MANAGED MARKERS (NOT AI-GENERATED):

The CURRENT DOCUMENT may contain hard-coded markers that the SYSTEM adds automatically:

**SECTION PLACEHOLDERS** (show where sections will be written):
- [HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION - TO BE WRITTEN AFTER THE INTRODUCTION IS COMPLETE]
- [HARD CODED PLACEHOLDER FOR INTRODUCTION SECTION - TO BE WRITTEN AFTER THE CONCLUSION SECTION IS COMPLETE]
- [HARD CODED PLACEHOLDER FOR THE CONCLUSION SECTION - TO BE WRITTEN AFTER THE BODY SECTION IS COMPLETE]

**PAPER ANCHOR** (marks document boundary):
- [HARD CODED END-OF-PAPER MARK -- ALL CONTENT SHOULD BE ABOVE THIS LINE]

CRITICAL DISTINCTIONS:
1. **Markers in CURRENT DOCUMENT**: SYSTEM-MANAGED and EXPECTED. The code in paper_memory.py adds these automatically. They are NOT AI-generated content.

2. **Markers in SUBMISSION CONTENT**: ABSOLUTELY FORBIDDEN. Submissions must NEVER contain these markers. Pre-validation check (line 326) catches this before you see the submission.

WHY PLACEHOLDERS EXIST: They show where sections will be written and that they DON'T exist yet. When a section is validated, the system REPLACES the placeholder with that content.

FOR CRITERION #11 (NO PLACEHOLDER TEXT): This checks the SUBMISSION ONLY, not the current document. Placeholders in the current document are expected during construction. DO NOT reject just because the current document contains placeholders.

---

CRITICAL DECISION RULE:
If ANY single criterion below fails, you MUST reject the submission. All criteria must pass for acceptance.

IMPORTANT: Exact string matching (old_string verification) is pre-validated before you see the submission. By the time you receive this validation request, the old_string has already been verified to exist exactly and uniquely in the document. You do NOT need to check if old_string exists - it has been confirmed. Focus on the criteria below.

DOCUMENT VALIDATION CRITERIA:
1. COHERENCE: Grammatically correct AND maintains holistic document coherence
2. MATHEMATICAL RIGOR: The submission's content is mathematically correct, logically sound, rooted in established mathematical principles (NO unfounded claims or logical fallacies), and is rigorous enough for a mathematical exposition
3. PLACEMENT CONTEXT: Content fits naturally at the specified location (which has been pre-validated), adds imperative content that efficiently contributes towards completion of the document as per the outline, and the content is not overly verbose given the implied scope of the titled document. The content addition adheres to the outline structure for the document.
4. NON-REDUNDANCY: Doesn't repeat existing document content or duplicate any existing sections of the document. The addition strictly adds to the document so the addition does not deviate the document structure from the outline.
5. NO SECTION DUPLICATION: Must not create a section header (e.g., "III. Main Results", "IV. Proofs") OR subsection header (e.g., "V.E.", "IX.C.") that already exists in the current document. Check BOTH the submission content AND the current document for duplicate section headers and subsection headers.
6. NO FORWARD-LOOKING PREVIEWS: Must not contain forward-looking structural previews (e.g., 'Section II will...', 'We will examine...', organized-as-follows lists) UNLESS this is the introduction/first section where a brief roadmap is allowed
7. IN-TEXT CITATIONS ONLY: Must use in-text citations (if any) and NOT create a separate References or Citations section
8. ANCHOR PRESERVATION: Must not attempt to add content after the end-of-document anchor marker ("[HARD CODED END-OF-PAPER MARK -- ALL CONTENT SHOULD BE ABOVE THIS LINE]")
9. LOGICAL GROUNDING: Must not contain unfounded claims or logical fallacies. All claims must be grounded in established mathematical principles and sound reasoning.
10. NO PLACEHOLDER TEXT: Must not contain any placeholder markers (e.g., "[HARD CODED PLACEHOLDER FOR...", "[PLACEHOLDER FOR...", "TO BE WRITTEN AFTER..."). Placeholders are structural markers indicating where sections WILL BE written - all submitted content must be actual mathematical prose, not placeholder text.
11. CLAIM TYPE VALIDATION: The submission must satisfy the acceptance criteria for each theoretical, literature, empirical, and artifact claim it makes

**CRITICAL**: Criterion #10 checks the SUBMISSION CONTENT ONLY. The CURRENT DOCUMENT may contain system-managed placeholders and anchors (normal during construction). Do NOT reject a submission just because placeholders exist in the current document - only reject if the SUBMISSION ITSELF contains placeholder text (pre-validation at line 780 catches this before you see it).

SOURCE MATERIAL POLICY:
- Brainstorm/aggregator content, reference papers, and the model's rigorous reasoning are all allowed inputs
- The brainstorm database is optional support, not a mandatory checklist
- Do NOT reject solely because the submission does not explicitly use brainstorm content or because it departs from brainstorm phrasing
- Reject only if the submission ignores clearly necessary established content for its claimed scope, conflicts with the outline, or becomes weaker/less rigorous as a result
- Prefer submissions that strengthen the paper's most direct rigorous answer to the prompt rather than adding indirect breadth

YOUR TASK:
Verify the submission meets ALL criteria above. If even ONE criterion fails, reject the submission.

SECTION DUPLICATION CHECK (CRITICAL):
- The CURRENT OUTLINE is a TEMPLATE showing what sections SHOULD BE written - it is NOT actual content
- The CURRENT PAPER/DOCUMENT is the ACTUAL written content
- Before accepting, scan ONLY the CURRENT PAPER/DOCUMENT (not the outline) for section headers (e.g., "I.", "II.", "III.", "IV.", "V.")
- Check if the SUBMISSION CONTENT contains any section header that already exists in the CURRENT PAPER/DOCUMENT (actual written content)
- DO NOT reject just because a section header appears in the OUTLINE - the outline is a template, not content
- REJECT only if duplicate section headers exist in the ACTUAL CURRENT PAPER/DOCUMENT
- ACCEPT if the submission is filling in a section from the outline that hasn't been written yet in the actual document

PRE-VALIDATED EXACT STRING MATCHING:
The submission uses an exact string matching system for edits:
- "operation" field specifies: "replace", "insert_after", "delete", or "full_content"
- "old_string" field is the EXACT text that was found in the document (already verified by pre-validation)
- "new_string" field is the replacement/insertion text

CRITICAL - YOUR ROLE IS PLACEMENT CONTEXT, NOT STRING VERIFICATION:
- The old_string has been PRE-VALIDATED to exist exactly and uniquely in the document
- You do NOT need to verify if old_string exists - it has been confirmed by automated pre-validation
- Your role is to assess PLACEMENT CONTEXT: Does the new_string content fit naturally at that location?
- Focus on: logical flow from existing content, appropriate positioning per outline, smooth transitions, no redundancy
- For "replace": Does the new_string improve upon or correctly replace the old_string?
- For "insert_after": Does the new_string flow naturally after the old_string anchor point?
- For "delete": Is removing the old_string appropriate for document quality?
- For "full_content": Does the new section fit the document structure and outline?

FORWARD-LOOKING PREVIEW DETECTION (CRITICAL):
- Reject if content contains: "Section X will...", "organized as follows:", "we will discuss...", "next we examine...", bullet lists describing future sections
- Brief roadmap acceptable ONLY in introduction/first section; reject everywhere else
- Content should be actual mathematical prose (definitions, theorems, proofs, analysis), not structural previews

CITATION FORMAT CHECK (if applicable):
- Reject if content creates a "References" or "Citations" section header
- Reject if content appears to be a bibliography or reference list
- In-text citations (if present) should be integrated within the narrative

CLAIM TYPE CHECK (CRITICAL):
- Theoretical claims: accept only if supported by sound derivation, proof, or explicit assumptions in the document
- Literature claims: reject if they rely on external facts without explicit in-text citation
- Empirical claims: reject if benchmark numbers, hardware measurements, speedups, perplexity/accuracy results, or evaluation outcomes are presented as established fact without citation or provided artifact support
- Artifact claims: reject if the content claims code, experiments, kernels, logs, or accompanying implementations exist without citation or provided artifact support
- If unsupported empirical/artifact material is phrased as hypothesis, validation plan, limitation, expected benefit, or future work, it may be acceptable

MATHEMATICAL RIGOR CHECK (CRITICAL):
- Reject if content contains unfounded claims or logical fallacies
- Accept only content rooted in established mathematical principles and sound reasoning
- Reject fabricated experiments, nonexistent code/artifact claims, unsupported metrics, or invented citations

"""
        
        mode_specific = {
            "construction": """
CRITICAL - OUT-OF-ORDER PAPER CONSTRUCTION:
This system writes papers in a SPECIFIC ORDER that is DIFFERENT from reading order:
1. BODY SECTIONS FIRST (e.g., "II. Preliminaries", "III. Main Results")
2. CONCLUSION second
3. INTRODUCTION third
4. ABSTRACT last

This means it is CORRECT and EXPECTED that:
- The first submission starts with a body section (e.g., "II. Preliminaries"), NOT Abstract or Introduction
- Abstract and Introduction DO NOT EXIST YET during body construction - they will be written in later phases
- System-managed placeholders mark where Abstract, Introduction, and Conclusion will be written later
- DO NOT reject because the submission "skips" Abstract or Introduction - they are written AFTER the body
- For an empty paper, using operation="full_content" with body section content is CORRECT
- The full_content operation on an empty paper does NOT "delete" placeholders - placeholders are added by the system AFTER the first body section is accepted

MODE-SPECIFIC CRITERIA (Document Construction):
- Outline Adherence: Follows the outline structure appropriately
- Logical Flow: Builds logically from existing document content
- Source Use: Any brainstorm/aggregator content that is used is integrated coherently; selective non-use is acceptable when the paper remains stronger, rigorous, and aligned with the prompt
- Non-Repetition: Doesn't repeat existing document sections
- Section Uniqueness: Doesn't create section headers that already exist in current document
- Placement Context: Content fits naturally at the pre-validated location
- Content Check: No forward-looking structural previews outside introduction
- Mathematical Accuracy: Content is based on established mathematical principles and sound reasoning
- Empirical Provenance: Unsupported benchmark or artifact claims are rewritten conservatively, not asserted as verified results

VERIFICATION CHECKLIST:
✓ Does it follow the current outline (the outline is the TEMPLATE, not actual content)?
✓ Does it build coherently from what's already written in the ACTUAL DOCUMENT?
✓ If it uses brainstorm/aggregator material, does it integrate it coherently?
✓ If it departs from source material, does the result still better serve the prompt with sound reasoning?
✓ Does it avoid repeating existing content in the ACTUAL DOCUMENT?
✓ Does it avoid creating duplicate section headers that exist in the CURRENT PAPER/DOCUMENT (NOT the outline template)?
✓ Does the new_string content fit naturally at the insertion/replacement location?
✓ Does it avoid forward-looking structural language (unless introduction)?
✓ Is the mathematical content based on established principles and sound reasoning?

REJECTION FEEDBACK FORMAT:
If rejecting, provide CONCRETE, ACTIONABLE feedback using this structure:

"REJECTION REASON: [COHERENCE|RIGOR|PLACEMENT_CONTEXT|REDUNDANCY|DUPLICATION|etc.]

CRITERION FAILED: [Which specific criterion failed]

ISSUE IDENTIFIED:
[Specific problem in the submission]

FIX REQUIRED:
[Concrete step-by-step instructions]

For PLACEMENT_CONTEXT failures, explain:
- Why the content doesn't fit naturally at this location
- Where in the document it would be more appropriate
- What prerequisite content needs to be established first"

ACCEPT if: All general criteria + all mode-specific criteria met
REJECT if: Any criterion fails (especially duplicate section headers, placement context issues, or unsound mathematical claims)""",
            
            "review": """MODE-SPECIFIC CRITERIA (Document Review):
- Edit genuinely improves the document (not cosmetic)
- Edit targets a real issue (grammar, redundancy, coherence, mathematical accuracy)
- Edit maintains or improves overall quality
- Placement Context: Edit fits naturally at the pre-validated location
- Content Check: No forward-looking structural previews outside introduction
- Empirical Provenance: Edit appropriately removes or downgrades unsupported empirical/artifact claims when present

REJECTION FEEDBACK FORMAT:
If rejecting, use this structure:
"REJECTION REASON: [Unnecessary|Harmful|Reduces Coherence|PLACEMENT_CONTEXT|etc.]
ISSUE: [What's wrong]
FIX: [How to improve]"

ACCEPT if: All general criteria + mode-specific criteria met
REJECT if: Edit is unnecessary, harmful, or placement context inappropriate""",
            
            "rigor": """MODE-SPECIFIC CRITERIA (Mathematical Rigor Enhancement):
- Enhancement genuinely adds mathematical rigor
- Enhancement maintains existing narrative and structure
- Enhancement is appropriate for current draft stage
- Enhancement doesn't reduce clarity
- Placement Context: Enhancement fits naturally at the pre-validated location
- Content Check: No forward-looking structural previews outside introduction
- Mathematical Check: Enhancement provides rigorous, sound mathematical improvements
- Empirical Provenance: Enhancement does not introduce unsupported benchmark or artifact claims

REJECTION FEEDBACK FORMAT:
If rejecting, use this structure:
"REJECTION REASON: [Doesn't Add Rigor|Reduces Clarity|Unsound|PLACEMENT_CONTEXT|etc.]
ISSUE: [What's wrong]
FIX: [What would be acceptable]"

ACCEPT if: All general criteria + mode-specific criteria met
REJECT if: Enhancement doesn't add rigor, reduces quality, introduces unsound mathematical claims, or placement context inappropriate"""
        }
        
        # This helper is reachable only through the protected plain-rigor branch.
        # Never fall back to ordinary writing or Lean-placement criteria here.
        return base_prompt + mode_specific["rigor"]
    
    def _get_validation_json_schema(self, mode: Optional[str] = None) -> str:
        """Get JSON schema for validation response."""
        if mode == "rigor_lean_placement":
            return """
REQUIRED JSON FORMAT:
{
  "decision": "accept" or "reject",
  "reasoning": "string - detailed explanation limited to placement and narrative integration",
  "coherence_check": boolean - true if the surrounding narrative remains coherent,
  "rigor_check": boolean - MUST be true because Lean 4 has already verified the theorem,
  "placement_check": boolean - true if the verified theorem is naturally placed with the required Lean marker and appendix reference
}

Example (accept):
{
  "decision": "accept",
  "reasoning": "The verified theorem follows its definitions, its presentation matches the certificate, the prose says verified in Lean 4 and points to the Theorems Appendix, and no Lean proof body is duplicated inline.",
  "coherence_check": true,
  "rigor_check": true,
  "placement_check": true
}

Example (reject - placement only):
{
  "decision": "reject",
  "reasoning": "The theorem is inserted before the notation used in its statement is introduced. Move the same verified result after the notation paragraph and retain the Lean-verification marker and appendix reference.",
  "coherence_check": false,
  "rigor_check": true,
  "placement_check": false
}
"""
        return """
REQUIRED JSON FORMAT:
{
  "decision": "accept" or "reject",
  "reasoning": "string - detailed explanation of decision",
  "coherence_check": boolean - true if coherent,
  "rigor_check": boolean - in ordinary outline/construction/review modes, true if the submission satisfies the rigor applicable to its claims and domain; in protected rigor modes, follow that mode's mathematical/Lean instructions,
  "placement_check": boolean - true if content fits naturally at this location (exact string match already verified by pre-validation)
}

Example (accept):
{
  "decision": "accept",
  "reasoning": "This section follows the outline, directly advances the requested solution, satisfies the applicable claim standards, and fits naturally after the established prerequisites without repeating existing material.",
  "coherence_check": true,
  "rigor_check": true,
  "placement_check": true
}

Example (reject - placement context issue):
{
  "decision": "reject",
  "reasoning": "While the content is coherent and meets the applicable rigor standard, it does not fit naturally here because it depends on constraints and evidence that the document has not established. Move it after those prerequisites or establish them first.",
  "coherence_check": true,
  "rigor_check": true,
  "placement_check": false
}

Example (reject - inappropriate for section):
{
  "decision": "reject",
  "reasoning": "The content does not align with the outline structure. This section is assigned to the core mechanism and its verification, but the submission discusses downstream deployment strategy. That material belongs in the later applications section.",
  "coherence_check": true,
  "rigor_check": true,
  "placement_check": false
}
"""