"""
Rigor & Proofs submitter agent for the compiler's rigor loop.

The rigor loop no longer rewrites paper text. Instead it runs a two-stage
Lean-4-verified-theorem flow (see RIGOR_LEAN_BUILD_PLAN.md):

    Stage 1 (discovery): pick a theorem worth formalizing using the full
        writing context.
    Stage 2 (formalization): hand the candidate to ProofFormalizationAgent
        for up to 5 Lean 4 attempts with error-feedback chaining.
    Stage 3 (novelty): classify the verified proof and persist it via
        proof_database.add_proof.
    Stage 4 (placement): either propose an inline edit that introduces the
        theorem with a "verified in Lean 4" marker and an appendix
        reference, or explicitly request appendix-only storage for extension
        theorems. The coordinator owns the 2-attempt validator retry loop
        and appendix insertion.

The Wolfram sub-mode that used to live here has been removed in Phase 2.
While Wolfram Alpha is enabled, Stage 1 discovery and Stage 2 formalization may
check calculations with the shared tool (backend/shared/wolfram_tool.py).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

from backend.shared.models import ModelConfig
from backend.autonomous.memory.paper_library import PaperLibrary
from backend.autonomous.agents.proof_formalization_agent import (
    _MANDATORY_FULL_SOURCE_CONTEXT_OVERFLOW_PREFIX as MANDATORY_FULL_SOURCE_CONTEXT_OVERFLOW_PREFIX,
)
from backend.autonomous.memory.proof_database import proof_database as autonomous_proof_database
from backend.compiler.core.compiler_rag_manager import compiler_rag_manager
from backend.compiler.memory.critique_rejection_memory import CritiqueRejectionMemory
from backend.compiler.memory.compiler_rejection_log import compiler_rejection_log
from backend.compiler.memory.outline_memory import outline_memory
from backend.compiler.memory.paper_memory import (
    paper_memory,
)
from backend.compiler.prompts.critique_prompts import build_critique_prompt
from backend.compiler.prompts.rigor_prompts import (
    build_rigor_placement_prompt,
    build_rigor_theorem_discovery_prompt,
)
from backend.shared.api_client_manager import api_client_manager
from backend.shared.config import rag_config, system_config
from backend.shared.json_key_recovery import KeySpec, ObjectSchema, recover_key_labels
from backend.shared.json_parser import parse_json, sanitize_model_output_for_retry_context
from backend.shared.model_error_utils import (
    is_non_retryable_model_error,
    is_transient_model_call_error,
)
from backend.shared.model_output_contract import (
    ModelOutputContractError,
    report_model_output_normalizations,
)
from backend.shared.response_extraction import extract_message_text
from backend.shared.prompt_feedback_budget import (
    fit_prompt_with_feedback,
    fit_prompt_with_feedback_async,
)
from backend.shared.provider_errors import ProviderContextLengthError
from backend.shared.provider_route_identity import merge_route_identity
from backend.shared.lean4_client import (
    LeanWorkspaceRepairRequiredError,
    is_lean_workspace_error_text,
    recover_lean_workspace,
)
from backend.shared.lean_proof_integrity import validate_full_lean_proof_integrity
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.openrouter_client import FreeModelExhaustedError, OpenRouterInvalidResponseError
from backend.shared.models import (
    CompilerSubmission,
    ProofAttemptFeedback,
    ProofCandidate,
    Submission,
)
from backend.shared.utils import count_tokens
from backend.shared.wolfram_tool import WOLFRAM_USE_LEAN

logger = logging.getLogger(__name__)

# Rigor discovery reply (rigor_prompts discovery contract, in prompt order).
# Only the three free-text rationale fields may be relabeled by key recovery.
RIGOR_DISCOVERY_SCHEMA = ObjectSchema(
    name="rigor_theorem_discovery",
    keys=(
        KeySpec("needs_theorem_work", value_type="bool"),
        KeySpec("theorem_statement"),
        KeySpec("formal_sketch"),
        KeySpec("source_excerpt"),
        KeySpec("theorem_origin"),
        KeySpec("placement_preference"),
        KeySpec("expected_novelty_tier"),
        KeySpec("prompt_relevance_rationale", repairable=True),
        KeySpec("novelty_rationale", repairable=True),
        KeySpec("why_not_standard_known_result", repairable=True),
        KeySpec("retry_existing_failure_id", required=False),
        KeySpec("reasoning"),
    ),
    allow_extra=frozenset({"solution_path_update"}),
)

_NOVEL_PROOF_TIERS = {
    "major_mathematical_discovery",
    "mathematical_discovery",
    "novel_variant",
    "novel_formulation",
}


@dataclass(frozen=True)
class _RigorReply:
    """One parsed Rigor & Proofs reply plus its not-yet-published normalizations.

    The caller publishes ``repairs`` (``model_output_normalized``) only after
    its own contract checks accept the reply, so a refused reply never shows
    an "Accepted ..." normalization.
    """

    data: Any
    repairs: tuple = ()
    task_id: str = ""


def _validate_discovery_reply(data: Any, *, role: str) -> dict:
    """Return the discovery reply object or raise ``ModelOutputContractError``.

    The reply must be one JSON object whose ``needs_theorem_work`` is a JSON
    bool: a string such as ``"false"`` or a missing key is never read as a
    decision.
    """
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        raise ModelOutputContractError(
            "The theorem-discovery reply must be one JSON object", role=role, stage="shape"
        )
    if "needs_theorem_work" not in data:
        raise ModelOutputContractError(
            "The theorem-discovery reply omitted its decision",
            role=role,
            stage="missing_key",
            missing_keys=("needs_theorem_work",),
        )
    if not isinstance(data["needs_theorem_work"], bool):
        raise ModelOutputContractError(
            "The theorem-discovery decision must be a JSON boolean (true or false)",
            role=role,
            stage="invalid_value",
            invalid_fields=("needs_theorem_work",),
        )
    return data


def _discovery_decline_reason(data: dict) -> str:
    """Return why a theorem proposal is declined before Lean cost, or ''."""
    if not str(data.get("theorem_statement") or "").strip():
        return "discovery returned empty theorem_statement"
    tier = str(data.get("expected_novelty_tier") or "").strip().lower()
    if tier == "not_novel":
        return "discovery marked theorem not_novel"
    if tier not in _NOVEL_PROOF_TIERS:
        return "discovery omitted a valid expected_novelty_tier"
    if not all(
        str(data.get(key) or "").strip()
        for key in (
            "prompt_relevance_rationale",
            "novelty_rationale",
            "why_not_standard_known_result",
        )
    ):
        return "discovery omitted required novelty/relevance rationales"
    return ""


def _is_rigor_model_call_failure(exc: Exception) -> bool:
    """Return true for provider/config failures that must not become declines."""
    from backend.shared.api_client_manager import RetryableProviderError

    message = str(exc or "").lower()
    return (
        isinstance(exc, (OpenRouterInvalidResponseError, RetryableProviderError))
        or is_non_retryable_model_error(exc)
        or is_transient_model_call_error(exc)
        or "model output incomplete" in message
        or "transient provider error" in message
        or "upstream provider timeout" in message
        or "response missing 'choices'" in message
    )


def _response_text(response: Any) -> str:
    """Return a completion's reply text, or "" when it carried no message."""
    choices = response.get("choices") if isinstance(response, dict) else None
    if not choices or not choices[0].get("message"):
        return ""
    return extract_message_text(choices[0]["message"])


def _normalize_string_field(value) -> str:
    """Normalize string field from LLM response (tolerates list-of-strings mistakes)."""
    if isinstance(value, list):
        logger.warning(f"LLM returned field as list (length {len(value)}), converting to string")
        return " ".join(str(item) for item in value if item)
    elif isinstance(value, str):
        return value
    elif value is None:
        return ""
    else:
        logger.warning(f"LLM returned field as {type(value)}, converting to string")
        return str(value)


def _strip_paper_markers_for_llm(paper_content: str) -> str:
    """Prepare paper text before handing it to the LLM.

    The submitter must see the same editable paper text that exact-match
    validation checks. Keep placeholders and theorem appendix bracket markers
    visible so old_string anchors can be copied verbatim from the real paper.
    """
    if not paper_content:
        return ""
    return paper_content.strip()


def _strip_generated_proofs_for_rigor_context(paper_content: str) -> str:
    """Remove generated theorem/proof appendix entries from proof-discovery context."""
    return PaperLibrary.strip_verified_proofs_from_content(paper_content or "")


def format_theorem_appendix_entry(
    *,
    proof_id: str,
    theorem_statement: str,
    lean_code: str,
    is_novel: bool,
    theorem_name: str = "",
    novelty_tier: str = "",
    placement_outcome: str = "appendix_fallback",
) -> str:
    """Format a verified-theorem entry for the Theorems Appendix.

    Used both when placement is inline (a short cross-reference stub) and
    when placement fails and the full entry is the only record (appendix
    fallback). Caller selects via `placement_outcome`.
    """
    header_name = theorem_name.strip() or proof_id
    tier_labels = {
        "major_mathematical_discovery": "Major Mathematical Discovery",
        "mathematical_discovery": "Mathematical Discovery",
        "novel_variant": "Novel Reformulation",
        "novel_formulation": "Novel Formalization",
    }
    novelty_label = tier_labels.get(novelty_tier, "Novel" if is_novel else "Known")
    status_suffix = {
        "appendix_fallback": "inline placement rejected; preserved here because Lean 4 verified the math",
        "appendix_requested": "stored here by rigor discovery request",
        "inline": "also placed inline in the body",
    }.get(placement_outcome, placement_outcome)

    lines = [
        f"Theorem ({proof_id}) [{novelty_label}] - {header_name}",
        f"Status: verified by Lean 4 ({status_suffix})",
        f"Statement: {theorem_statement.strip()}",
        "Lean 4 proof:",
        lean_code.strip() or "[lean code unavailable]",
        "---",
    ]
    return "\n".join(lines)


@dataclass
class RigorTheoremResult:
    """Bundle returned from submit_rigor_lean_theorem on a verified proof.

    The coordinator owns the 2-attempt validator loop and the appendix
    fallback, so the submitter returns everything the coordinator needs to
    drive retries without re-running discovery / formalization.
    """
    proof_id: str
    theorem_statement: str
    theorem_name: str
    lean_code: str
    is_novel: bool
    novelty_tier: str
    novelty_reasoning: str
    attempts: List[ProofAttemptFeedback]
    source_id: str
    initial_placement_submission: Optional[CompilerSubmission] = None
    # Retained for retry-prompt assembly
    formal_sketch: str = ""
    source_excerpt: str = ""
    theorem_origin: str = "existing_paper_claim"
    placement_preference: str = "inline"
    # Metadata pass-through
    metadata: Dict[str, Any] = field(default_factory=dict)


class HighParamSubmitter:
    """Rigor & Proofs submitter for the compiler's rigor loop.

    Drives the Lean-4-verified-theorem flow end-to-end: discovery -> 5 Lean
    attempts -> novelty classification -> persist -> initial placement
    submission. Placement retries are driven by `submit_rigor_placement_retry`
    (called by the coordinator after a validator rejection).
    """

    def __init__(
        self,
        model_name: str,
        user_prompt: str,
        websocket_broadcaster: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        *,
        validator_model: str = "",
        validator_context_window: Optional[int] = None,
        validator_max_tokens: Optional[int] = None,
        proof_database_store=None,
        proof_context_requesting_run_id: str = "",
        proof_competition=None,
    ):
        from backend.shared.models import ProofCompetitionConfig
        self.proof_competition = ProofCompetitionConfig.model_validate(proof_competition or {}).model_copy(deep=True)
        self._unavailable_proof_competitors: set[int] = set()
        self._competition_state = None
        self._competition_reporter = None
        self._competition_winner_event = None
        self.model_name = model_name
        self.proof_database = proof_database_store or autonomous_proof_database
        self.proof_context_requesting_run_id = proof_context_requesting_run_id
        # Rigor discovery receives compact existing-proof summaries separately.
        # Avoid injecting full Lean proof library text into the user prompt,
        # which would duplicate the paper appendix/proof-list context.
        self.user_prompt = user_prompt
        self.raw_user_prompt = user_prompt
        self.websocket_broadcaster = websocket_broadcaster
        self.validator_model = validator_model or model_name
        self.validator_context_window = (
            validator_context_window
            if validator_context_window is not None
            else system_config.compiler_validator_context_window
        )
        self.validator_max_tokens = (
            validator_max_tokens
            if validator_max_tokens is not None
            else system_config.compiler_validator_max_output_tokens
        )
        self._initialized = False
        self._standalone_session_id = f"standalone_{uuid.uuid4().hex[:12]}"
        self._source_material_context: str = ""
        self._source_material_label: str = ""
        self._rigor_proof_source_id: str = ""
        self._rigor_proof_source_title: str = ""

        # Task tracking for workflow panel and boost integration
        self.task_sequence: int = 0
        self.role_id = "compiler_high_param"
        self.task_tracking_callback: Optional[Callable[[str, str], None]] = None
        self.critique_task_sequence: int = 0
        self.critique_submission_count: int = 0
        self.critique_submitter_id: int = 1
        self.critique_rejection_memory = CritiqueRejectionMemory()

        # Populated by initialize()
        self.context_window: int = system_config.compiler_high_param_context_window
        self.max_output_tokens: int = system_config.compiler_high_param_max_output_tokens
        self.available_input_tokens: int = rag_config.get_available_input_tokens(
            self.context_window, self.max_output_tokens
        )

    # ------------------------------------------------------------------ setup

    def set_task_tracking_callback(self, callback: Callable[[str, str], None]) -> None:
        self.task_tracking_callback = callback

    def get_current_task_id(self) -> str:
        return f"comp_hp_{self.task_sequence:03d}"

    def set_source_material_context(self, content: str, label: str = "") -> None:
        """Set direct paper-source context used by rigor theorem discovery."""
        self._source_material_context = (content or "").strip()
        self._source_material_label = (label or "").strip()

    def set_rigor_proof_source(self, source_id: str = "", source_title: str = "") -> None:
        """Set the real paper source for rigor-created proof records."""
        self._rigor_proof_source_id = (source_id or "").strip()
        self._rigor_proof_source_title = (source_title or "").strip()

    def _get_direct_source_material_context(self, max_chars: Optional[int] = None) -> str:
        """Return direct source context, optionally bounded for diagnostic callers."""
        context = self._source_material_context.strip()
        if not context:
            return ""
        if max_chars is None:
            return context
        if len(context) <= max_chars:
            return context
        head = max_chars // 2
        tail = max_chars - head
        return (
            context[:head].rstrip()
            + "\n\n[... direct source context truncated; full source remains available through RAG ...]\n\n"
            + context[-tail:].lstrip()
        )

    def _get_paper_proof_source_content(self, current_paper: str) -> str:
        """Combine current paper with direct source material for formal proof attempts."""
        proof_paper = _strip_generated_proofs_for_rigor_context(current_paper)
        parts = [
            "CURRENT PAPER UNDER CONSTRUCTION:\n" + (proof_paper or "").strip(),
        ]
        source_context = self._get_direct_source_material_context()
        if source_context:
            label = self._source_material_label or "Source brainstorm / paper-writing database"
            parts.append(f"{label.upper()}:\n{source_context}")
        return "\n\n---\n\n".join(part for part in parts if part.strip())

    async def initialize(self) -> None:
        if self._initialized:
            return

        self.context_window = system_config.compiler_high_param_context_window
        self.max_output_tokens = system_config.compiler_high_param_max_output_tokens
        if int(self.validator_context_window or 0) <= 0 or int(self.validator_max_tokens or 0) <= 0:
            raise ValueError("Rigor & Proofs validator context and max output settings must be configured.")
        self.available_input_tokens = rag_config.get_available_input_tokens(
            self.context_window, self.max_output_tokens
        )
        await self.critique_rejection_memory.initialize()

        self._initialized = True
        logger.info(f"Rigor & Proofs submitter initialized with model: {self.model_name}")
        logger.info(
            f"Context budget: {self.available_input_tokens} tokens "
            f"(window: {self.context_window})"
        )

    # ------------------------------------------------------------ critique mode

    async def reset_critique_rejection_memory(self) -> None:
        """Clear critique feedback before a fresh post-body critique phase."""
        await self.critique_rejection_memory.reset()

    def next_critique_task_id(self, prefix: str = "critique_sub1") -> str:
        """Return a critique-phase task ID while keeping rigor task IDs stable."""
        task_id = f"{prefix}_{self.critique_task_sequence:03d}"
        self.critique_task_sequence += 1
        return task_id

    async def submit_critique(
        self,
        user_prompt: str,
        current_body: str,
        current_outline: str,
        aggregator_db: str,
        reference_papers: Optional[str] = None,
        existing_critiques: Optional[str] = None,
        accumulated_history: Optional[str] = None,
    ) -> Submission:
        """Generate post-body critique or a validated decline assessment.

        A reply that breaks the critique JSON contract gets one bounded retry;
        if it still does not match, ``ModelOutputContractError`` is raised. A
        prompt that cannot fit the configured window raises a context-overflow
        ``ValueError``. Provider failures propagate to shared recovery.
        """
        rejection_entries = await self.critique_rejection_memory.get_rejection_entries()

        def assemble(selected):
            return build_critique_prompt(
                user_prompt=user_prompt,
                current_body=current_body,
                current_outline=current_outline,
                aggregator_db=aggregator_db,
                reference_papers=reference_papers,
                critique_feedback=existing_critiques,
                rejection_feedback=self.critique_rejection_memory.render_rejections(selected),
                accumulated_history=accumulated_history,
            )

        fit = fit_prompt_with_feedback(
            rejection_entries,
            build_prompt=assemble,
            available_tokens=self.available_input_tokens,
        )
        prompt = fit.prompt
        visible_rejections = fit.retained_entries

        prompt_tokens = count_tokens(prompt)
        max_allowed = rag_config.get_available_input_tokens(
            self.context_window,
            self.max_output_tokens,
        )
        if prompt_tokens > max_allowed:
            raise ValueError(
                "Critique prompt too large for the Rigor & Proofs context window "
                f"({prompt_tokens} tokens > {max_allowed} tokens available)"
            )

        task_id = self.next_critique_task_id(f"critique_sub{self.critique_submitter_id}")
        if self.task_tracking_callback:
            self.task_tracking_callback("started", task_id)
        try:
            while True:
                try:
                    response = await api_client_manager.generate_completion(
                        task_id=task_id,
                        role_id=self.role_id,
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.max_output_tokens,
                        _moto_context_shed_pending=len(visible_rejections) > 1,
                    )
                    break
                except ProviderContextLengthError:
                    if len(visible_rejections) <= 1:
                        raise
                    visible_rejections = visible_rejections[1:]
                    prompt = assemble(visible_rejections)

            llm_output = _response_text(response)
            try:
                data = await self._parse_critique_reply(llm_output, task_id=task_id)
            except ModelOutputContractError as contract_error:
                logger.warning(
                    "Rigor & Proofs critique reply broke its JSON contract; one retry: %s",
                    contract_error,
                )
                data = await self._retry_critique_reply(
                    prompt=prompt,
                    failed_output=llm_output,
                    contract_error=contract_error,
                    task_id=task_id,
                    max_input_tokens=max_allowed,
                )
        finally:
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)

        is_decline = not data["critique_needed"]
        submission = Submission(
            submission_id=str(uuid.uuid4()),
            submitter_id=self.critique_submitter_id,
            content=str(data.get("submission") or ""),
            reasoning=data["reasoning"],
            chunk_size_used=512,
            timestamp=datetime.now(),
            is_decline=is_decline,
        )

        self.critique_submission_count += 1
        if is_decline:
            logger.info(
                "Rigor & Proofs declined critique (assessment #%s)",
                self.critique_submission_count,
            )
        else:
            logger.info(
                "Rigor & Proofs generated critique #%s",
                self.critique_submission_count,
            )
        return submission

    async def _parse_critique_reply(self, llm_output: str, *, task_id: str) -> Dict[str, Any]:
        """Parse one critique reply strictly; raise ``ModelOutputContractError``."""
        role = self.role_id
        if not llm_output.strip():
            raise ModelOutputContractError("The critique response was empty", role=role, stage="syntax")
        repairs: list = []
        try:
            data = parse_json(llm_output, repairs=repairs)
        except Exception as exc:
            raise ModelOutputContractError.syntax(exc, role=role) from exc
        if isinstance(data, list) and data and isinstance(data[0], dict):
            logger.warning("Rigor & Proofs critique returned array instead of object - using first element")
            data = data[0]
        if not isinstance(data, dict):
            raise ModelOutputContractError(
                "The critique response must be one JSON object", role=role, stage="shape"
            )
        if "critique_needed" not in data or "reasoning" not in data:
            raise ModelOutputContractError(
                "The critique response is missing required fields",
                role=role,
                stage="missing_key",
                missing_keys=[key for key in ("critique_needed", "reasoning") if key not in data],
            )
        if type(data["critique_needed"]) is not bool:
            raise ModelOutputContractError(
                "critique_needed must be true or false",
                role=role,
                stage="invalid_value",
                invalid_fields=("critique_needed",),
            )
        reasoning = data["reasoning"]
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ModelOutputContractError(
                "reasoning must be a non-empty string",
                role=role,
                stage="invalid_value",
                invalid_fields=("reasoning",),
            )
        if data["critique_needed"]:
            if "submission" not in data:
                raise ModelOutputContractError(
                    "submission is required when critique_needed is true",
                    role=role,
                    stage="missing_key",
                    missing_keys=("submission",),
                )
            if not isinstance(data["submission"], str) or not data["submission"].strip():
                raise ModelOutputContractError(
                    "submission must be non-empty text when critique_needed is true",
                    role=role,
                    stage="invalid_value",
                    invalid_fields=("submission",),
                )
        # Published only once the reply is accepted.
        await report_model_output_normalizations(role, repairs, task_id=task_id)
        return data

    async def _retry_critique_reply(
        self,
        *,
        prompt: str,
        failed_output: str,
        contract_error: ModelOutputContractError,
        task_id: str,
        max_input_tokens: int,
    ) -> Dict[str, Any]:
        """Run the one bounded contract retry for a critique reply."""
        retry_prompt = (
            "Your previous response did not match the required JSON format.\n\n"
            f"ERROR: {contract_error}\n\n"
            "Please respond again with ONLY the JSON object, no markdown."
        )
        messages = [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": sanitize_model_output_for_retry_context(failed_output, max_chars=2000),
            },
            {"role": "user", "content": retry_prompt},
        ]
        if sum(count_tokens(str(message["content"])) for message in messages) > max_input_tokens:
            # The conversation does not fit; resend the original prompt alone.
            messages = [{"role": "user", "content": prompt}]
        retry_task_id = f"{task_id}_retry"
        response = await api_client_manager.generate_completion(
            task_id=retry_task_id,
            role_id=self.role_id,
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_output_tokens,
        )
        return await self._parse_critique_reply(_response_text(response), task_id=retry_task_id)

    async def handle_critique_rejection(self, summary: str, content: str) -> None:
        """Store critique rejection feedback for later critique attempts."""
        await self.critique_rejection_memory.add_rejection(summary, content)
        logger.info("Critique rejected - Rigor & Proofs feedback stored: %s...", summary[:100])

    # -------------------------------------------------------- broadcast helpers

    async def _broadcast(self, event: str, data: Dict[str, Any]) -> None:
        if not self.websocket_broadcaster:
            return
        # Live Activity names the proof model that made the work.
        if not data.get("proof_model"):
            data = {**data, "proof_model": data.get("competitor_model") or self.model_name}
        try:
            await self.websocket_broadcaster(event, data)
        except Exception as exc:
            logger.debug("Rigor broadcast failed (%s): %s", event, exc)

    # -------------------------------------------------------- session helpers

    def _resolve_session_id(self) -> str:
        """Best-effort session id for proof / failure tracking.

        When the autonomous session manager is active, the active proof database is
        already storing in the session directory. Otherwise each manual
        compiler instance gets its own id so failed theorem candidates do not
        bleed into later standalone compiler runs.
        """
        sm = getattr(self.proof_database, "_session_manager", None)
        if sm is not None and getattr(sm, "is_session_active", False):
            return str(getattr(sm, "session_id", "") or "autonomous_active")
        return self._standalone_session_id

    def _compiler_source_id(self) -> str:
        """Source id used on ProofRecord / failed candidate storage.

        Prefer the actual paper id supplied by the compiler coordinator. The
        manual fallback stays filename-safe because failed-candidate storage
        also keys off this id.
        """
        return self._rigor_proof_source_id or f"manual_compiler_{self._resolve_session_id()}"

    def _compiler_source_title(self) -> str:
        """Human-readable source title for rigor-created proof records."""
        return self._rigor_proof_source_title or "Compiler Rigor Theorem"

    # ---------------------------------------------------- context assembly

    async def _build_rigor_rag_context(
        self,
        *,
        query_seed: str,
        reserved_tokens: int,
    ) -> str:
        """Retrieve RAG evidence for the rigor prompts.

        Mirrors the WritingSubmitter.submit_construction budget
        pattern: outline + paper are direct-injected by the caller, so
        we exclude them from RAG. The remaining budget goes to the
        RAG offload priority (Shared Training DB -> Local Submitter DB
        -> Rejection Log -> User Upload Files) handled inside the
        aggregator RAG manager.
        """
        max_allowed = rag_config.get_available_input_tokens(
            self.context_window, self.max_output_tokens
        )
        remaining = max_allowed - reserved_tokens
        if remaining <= 0:
            logger.warning(
                "Skipping rigor RAG retrieval because mandatory direct context uses the configured input budget "
                f"(reserved={reserved_tokens}, max_input={max_allowed})."
            )
            return ""

        try:
            context_pack = await compiler_rag_manager.retrieve_for_mode(
                query=query_seed,
                mode="rigor",
                max_tokens=remaining,
                exclude_sources=["compiler_outline.txt", "compiler_paper.txt"],
            )
            return context_pack.text or ""
        except Exception as exc:
            logger.warning("Rigor RAG retrieval failed (%s); proceeding without RAG", exc)
            return ""

    # -------------------------------------------------------- public entrypoint

    async def submit_rigor_lean_theorem(self) -> Optional[RigorTheoremResult]:
        """Run discovery + 5 Lean 4 attempts + novelty + initial placement.

        Returns a RigorTheoremResult on a verified proof (coordinator then
        drives the 2-attempt placement validator loop + appendix fallback).
        Returns None on any decline path: no theorem worth trying, 5 Lean
        attempts failed, or the placement submitter refused on attempt 1.
        """
        # Guard: if Lean 4 is disabled system-wide, there is nothing this
        # submitter can do - the coordinator also guards on this but we add
        # a belt-and-suspenders check here so callers can't bypass it.
        if not system_config.lean4_enabled:
            logger.info("submit_rigor_lean_theorem: Lean 4 disabled; declining rigor cycle")
            return None
        # Known-broken Lean stops the compiler before discovery spends a model
        # call on a theorem that cannot be checked.
        await recover_lean_workspace()

        logger.info("Rigor cycle: Stage 1 - theorem discovery")
        await self._load_competition_state()
        discovery = (self._competition_state.data.get("discovery")
                     if self._competition_state else None)
        if discovery is None:
            discovery = await self._step_discovery()
        if discovery is None:
            logger.info("Rigor cycle: discovery declined")
            return None

        theorem_statement = str(discovery.get("theorem_statement") or "").strip()
        formal_sketch = str(discovery.get("formal_sketch") or "").strip()
        source_excerpt = str(discovery.get("source_excerpt") or "").strip()
        retry_failure_id = str(discovery.get("retry_existing_failure_id") or "").strip()
        theorem_origin = str(discovery.get("theorem_origin") or "").strip()
        placement_preference = str(discovery.get("placement_preference") or "").strip()
        expected_novelty_tier = str(discovery.get("expected_novelty_tier") or "").strip().lower()
        prompt_relevance_rationale = str(discovery.get("prompt_relevance_rationale") or "").strip()
        novelty_rationale = str(discovery.get("novelty_rationale") or "").strip()
        why_not_standard_known_result = str(
            discovery.get("why_not_standard_known_result") or ""
        ).strip()

        if theorem_origin not in {
            "existing_paper_claim",
            "extension_from_partial_work",
            "extension_from_user_prompt",
        }:
            theorem_origin = "existing_paper_claim"

        if placement_preference not in {"inline", "appendix_only"}:
            placement_preference = "inline"

        if theorem_origin in {
            "extension_from_partial_work",
            "extension_from_user_prompt",
        }:
            # Extension proofs are useful evidence for the paper, but they
            # should not silently mutate the main body narrative.
            placement_preference = "appendix_only"

        logger.info(
            "Rigor cycle: Stage 2 - Lean 4 formalization (up to 5 attempts), "
            f"retry_failure_id={retry_failure_id or 'none'}"
        )

        candidate = ProofCandidate(
            theorem_id=retry_failure_id or f"compiler_rigor_{uuid.uuid4().hex[:12]}",
            statement=theorem_statement,
            formal_sketch=formal_sketch,
            expected_novelty_tier=expected_novelty_tier,
            prompt_relevance_rationale=prompt_relevance_rationale,
            novelty_rationale=novelty_rationale,
            why_not_standard_known_result=why_not_standard_known_result,
            source_excerpt=source_excerpt,
            origin_source_id=self._compiler_source_id() if retry_failure_id else "",
        )

        if self._competition_state:
            saved_candidate = self._competition_state.data.get("candidate")
            if saved_candidate:
                candidate = ProofCandidate.model_validate(saved_candidate)
            else:
                self._competition_state.data = {"discovery": discovery, "competitors": {}}
                self._competition_state.data["candidate"] = candidate.model_dump(mode="json")
                await self._competition_state.save()
        formalizer_result = await self._step_formalize(candidate, theorem_statement)
        if formalizer_result is None:
            await self.complete_competition_placement()
            return None

        theorem_name, lean_code, attempts, integrity = formalizer_result

        stored_theorem_statement = (
            integrity.actual_theorem_statement.strip()
            or theorem_statement
        )
        stored_theorem_name = (
            integrity.actual_theorem_name.strip()
            or theorem_name
        )
        stored_formal_sketch = formal_sketch
        verification_notes = "Produced by compiler rigor loop (HighParamSubmitter)."
        if integrity.category in {"statement_downshifted", "statement_alignment_uncertain", "statement_alignment_unavailable"}:
            stored_formal_sketch = (
                f"{stored_formal_sketch}\n\n"
                f"Original intended theorem candidate: {theorem_statement}\n"
                f"Statement-alignment classification: {integrity.category}. "
                f"{integrity.reason or integrity.downshift_reason}"
            ).strip()
            verification_notes = (
                "Produced by compiler rigor loop (HighParamSubmitter). "
                "Lean accepted the proof; MOTO preserved it under the actual "
                "Lean-verified statement instead of discarding it for candidate mismatch."
            )
            await self._broadcast(
                "proof_downshifted",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "theorem_id": candidate.theorem_id,
                    "intended_theorem_statement": theorem_statement,
                    "theorem_statement": stored_theorem_statement,
                    "category": integrity.category,
                    "reason": integrity.reason or integrity.downshift_reason,
                },
            )

        logger.info("Rigor cycle: Stage 3 - novelty classification + persistence")
        novelty_result = await self._competition_registration(
            theorem_statement=stored_theorem_statement,
            theorem_name=stored_theorem_name,
            lean_code=lean_code,
            formal_sketch=stored_formal_sketch,
            attempts=attempts,
            verification_notes=verification_notes,
            alignment_category=integrity.category,
        )
        if novelty_result is None:
            return None
        is_novel, novelty_reasoning, stored_record, duplicate = novelty_result

        await self._broadcast(
            "proof_verified",
            {
                "source_type": "compiler_rigor",
                "source_id": self._compiler_source_id(),
                "theorem_id": candidate.theorem_id,
                "theorem_statement": stored_theorem_statement,
                "intended_theorem_statement": theorem_statement,
                "proof_id": stored_record.proof_id,
                "is_novel": is_novel,
                "novelty_tier": stored_record.novelty_tier,
                "novelty_reasoning": novelty_reasoning,
            },
        )
        await self._broadcast(
            "proof_check_complete",
            {
                "source_type": "compiler_rigor",
                "source_id": self._compiler_source_id(),
                "source_title": self._compiler_source_title(),
                "trigger": "rigor_loop",
                "verified_count": 1,
                "novel_count": 1 if is_novel and not duplicate else 0,
                "total_candidates": 1,
                "proof_id": stored_record.proof_id,
                "theorem_id": candidate.theorem_id,
                "theorem_statement": stored_theorem_statement,
                "is_novel": is_novel,
                "novelty_tier": stored_record.novelty_tier,
                "novelty_reasoning": novelty_reasoning,
                "duplicate": duplicate,
                "message": "Compiler rigor proof verified, ranked, and indexed.",
            },
        )

        # If we retried a previously-failed candidate and it succeeded, mark it
        # resolved so it stops appearing in future failure-hint lists.
        if retry_failure_id:
            try:
                await self.proof_database.mark_resolved_retry(
                    source_brainstorm_id=self._compiler_source_id(),
                    theorem_id=retry_failure_id,
                    proof_id=stored_record.proof_id,
                )
            except Exception as exc:
                logger.debug("mark_resolved_retry failed (non-fatal): %s", exc)

        initial_submission = None
        if placement_preference == "appendix_only":
            logger.info(
                "Rigor cycle: discovery requested appendix-only placement "
                "(origin=%s)",
                theorem_origin,
            )
        else:
            logger.info("Rigor cycle: Stage 4 - initial placement proposal")
            initial_submission = await self._step_initial_placement(
                proof_id=stored_record.proof_id,
                theorem_statement=stored_theorem_statement,
                theorem_name=stored_theorem_name,
                lean_code=lean_code,
                is_novel=is_novel,
            )

        return RigorTheoremResult(
            proof_id=stored_record.proof_id,
            theorem_statement=stored_theorem_statement,
            theorem_name=stored_theorem_name,
            lean_code=lean_code,
            is_novel=is_novel,
            novelty_tier=stored_record.novelty_tier,
            novelty_reasoning=novelty_reasoning,
            attempts=attempts,
            source_id=self._compiler_source_id(),
            initial_placement_submission=initial_submission,
            formal_sketch=stored_formal_sketch,
            source_excerpt=source_excerpt,
            theorem_origin=theorem_origin,
            placement_preference=placement_preference,
            metadata={
                "retry_failure_id": retry_failure_id,
                "attempt_count": len(attempts),
                "theorem_origin": theorem_origin,
                "placement_preference": placement_preference,
                "intended_theorem_statement": theorem_statement,
                "statement_alignment_category": integrity.category,
                "duplicate": duplicate,
            },
        )

    # --------------------------------------------------------- stage 1

    async def _step_discovery(self) -> Optional[dict]:
        """Ask the LLM whether a Lean 4 theorem is worth pursuing right now."""
        current_outline = await outline_memory.get_outline()
        current_paper_raw = await paper_memory.get_paper()
        current_paper = _strip_generated_proofs_for_rigor_context(
            _strip_paper_markers_for_llm(current_paper_raw)
        )

        # Existing verified proofs - compact blob of statements so the model
        # can recognize duplicates without blowing the token budget.
        existing_proofs: List[dict] = []
        try:
            for record in await self.proof_database.get_all_proofs_for_live_context(
                self.proof_context_requesting_run_id or self._resolve_session_id()
            ):
                existing_proofs.append(
                    {
                        "proof_id": record.proof_id,
                        "novel": record.novel,
                        "theorem_statement": record.theorem_statement,
                    }
                )
        except Exception as exc:
            logger.debug("proof_database.get_all_proofs failed: %s", exc)

        try:
            failure_hints = await self.proof_database.get_recent_failure_hints(
                self._compiler_source_id(), limit=5
            )
        except Exception as exc:
            logger.debug("proof_database.get_recent_failure_hints failed: %s", exc)
            failure_hints = []

        source_material_context = self._get_direct_source_material_context()
        max_allowed = rag_config.get_available_input_tokens(
            self.context_window, self.max_output_tokens
        )
        rejection_entries = await compiler_rejection_log.get_rejection_entries(limit=5)

        async def assemble_discovery(selected, evidence=""):
            return await build_rigor_theorem_discovery_prompt(
                user_prompt=self.user_prompt,
                current_outline=current_outline,
                current_paper=current_paper,
                rag_evidence=evidence,
                existing_verified_proofs=existing_proofs,
                recent_failure_hints=failure_hints,
                source_material_context=source_material_context,
                source_material_label=self._source_material_label,
                rejection_history=compiler_rejection_log.render_rejections(selected),
            )

        base_fit = await fit_prompt_with_feedback_async(
            rejection_entries,
            build_prompt=assemble_discovery,
            available_tokens=max_allowed,
        )
        base_prompt = base_fit.prompt
        visible_rejections = base_fit.retained_entries
        if count_tokens(base_prompt) > max_allowed:
            raise ValueError(
                "Rigor discovery prompt exceeds available input budget with mandatory full source context "
                f"({count_tokens(base_prompt)} tokens > {max_allowed} tokens). Source material was not "
                "silently truncated; choose a larger Rigor & Proofs context window or reduce source size."
            )

        mandatory_tokens = count_tokens(base_prompt)
        query_seed = (self.raw_user_prompt + " " + current_paper[-1500:]).strip()
        rag_evidence = await self._build_rigor_rag_context(
            query_seed=query_seed,
            reserved_tokens=mandatory_tokens,
        )

        prompt = await assemble_discovery(visible_rejections, rag_evidence)
        from backend.shared.solution_path.integration import with_budgeted_solver_plan
        prompt = with_budgeted_solver_plan(
            prompt,
            getattr(self, "solution_path_manager", None),
            self.available_input_tokens,
        )

        if count_tokens(prompt) > max_allowed:
            logger.warning("Rigor discovery prompt too large; retrying without RAG evidence")
            prompt = base_prompt
        prompt_tokens = count_tokens(prompt)
        if prompt_tokens > max_allowed:
            raise ValueError(
                "Rigor discovery prompt exceeds available input budget "
                f"({prompt_tokens} tokens > {max_allowed} tokens) even without RAG evidence."
            )

        reply = await self._call_llm_and_parse(
            prompt=prompt,
            task_label="rigor_discovery",
            wolfram_use=WOLFRAM_USE_LEAN,
            provider_overflow_rebuild=(
                (lambda: assemble_discovery(visible_rejections[1:], ""))
                if len(visible_rejections) > 1
                else None
            ),
            schema=RIGOR_DISCOVERY_SCHEMA,
            validate=lambda parsed: _validate_discovery_reply(parsed, role=self.role_id),
        )
        if reply is None:
            return None
        data = reply.data
        if data["needs_theorem_work"]:
            decline_reason = _discovery_decline_reason(data)
            if decline_reason:
                logger.info("Rigor cycle: %s; declining before Lean cost", decline_reason)
                return None
        await self._publish_rigor_repairs(reply)
        return data if data["needs_theorem_work"] else None

    # --------------------------------------------------------- stage 2

    async def _competition_registration(self, *, alignment_category=None, **kwargs):
        saved = self._competition_state.data.get("registration") if self._competition_state else None
        if self._competition_state and not saved:
            # Registration may have committed immediately before cancellation.
            # Recover only this occurrence, not an arbitrary canonical duplicate.
            theorem_id = self._competition_state.data.get("candidate", {}).get("theorem_id")
            if theorem_id:
                for record in await self.proof_database.get_all_proofs():
                    if (record.theorem_id == theorem_id and record.source_id == self._compiler_source_id()
                            and record.run_id == self._competition_state.identity["run_id"]
                            and record.lean_code == kwargs["lean_code"]):
                        saved = {"record": record.model_dump(mode="json"), "duplicate": False}
                        self._competition_state.data["registration"] = saved
                        await self._competition_state.save()
                        break
        if saved:
            from backend.shared.models import ProofRecord
            record = ProofRecord.model_validate(saved["record"])
            result = record.novel, record.novelty_reasoning, record, saved["duplicate"]
        else:
            result = await self._step_assess_novelty_and_store(**kwargs)
            if result and self._competition_state:
                self._competition_state.data["registration"] = {
                    "record": result[2].model_dump(mode="json"), "duplicate": result[3],
                }
                await self._competition_state.save()
        if result and self._competition_reporter and self._competition_winner_event:
            await self._competition_reporter.registered(
                winner=self._competition_winner_event, proof_id=result[2].proof_id,
                alignment_category=alignment_category, novelty_tier=result[2].novelty_tier,
            )
        return result

    async def _load_competition_state(self):
        if not self.proof_competition.enabled:
            return
        from pathlib import Path
        from backend.compiler.memory.proof_competition_state import CompilerCompetitionState
        base = Path(getattr(self.proof_database, "_base_dir", ""))
        if base.name != "proofs" or base.parent.parent.resolve() != Path(system_config.auto_sessions_base_dir).resolve():
            return
        self._competition_state = CompilerCompetitionState(
            base.parent, self.proof_context_requesting_run_id or self._resolve_session_id(),
            self._compiler_source_id(),
        )
        await self._competition_state.load()

    async def complete_competition_placement(self):
        if self._competition_state:
            self._competition_state.data = {}
            await self._competition_state.save()

    async def _step_formalize(
        self,
        candidate: ProofCandidate,
        theorem_statement: str,
    ) -> Optional[tuple]:
        """Run up to 5 Lean 4 attempts with feedback chaining.

        Returns (theorem_name, lean_code, attempts, integrity) on success, None on
        all-5-fail. On failure, records the candidate in proof_database so
        future rigor cycles can see it as an open high-impact proof target.
        """
        current_paper_raw = await paper_memory.get_paper()
        current_paper = _strip_paper_markers_for_llm(current_paper_raw)
        proof_source_content = self._get_paper_proof_source_content(current_paper)
        if self._competition_state:
            if "source_content" not in self._competition_state.data:
                self._competition_state.data["source_content"] = proof_source_content
                await self._competition_state.save()
            proof_source_content = self._competition_state.data["source_content"]

        # Imported lazily to avoid a circular-import chain through the
        # autonomous agents package at module load time.
        from backend.autonomous.agents.proof_formalization_agent import (
            ProofFormalizationAgent,
        )

        formalizer = ProofFormalizationAgent(
            model_id=self.model_name,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
            role_id="compiler_rigor_formalization",
            **({"strict_execution_errors": True} if self.proof_competition.enabled else {}),
        )
        proof_label = "A"
        competition_reporter = None
        competitor_index = 0
        competitor_attempts = 0
        if self.proof_competition.enabled:
            from backend.autonomous.core.proof_competition_reporting import CompetitionReporter
            from backend.autonomous.core.proof_competition import fingerprint
            from pathlib import Path
            store_path = Path(getattr(self.proof_database, "_base_dir", ""))
            if store_path.name == "proofs" and store_path.parent.parent.resolve() == Path(system_config.auto_sessions_base_dir).resolve():
                primary_route = api_client_manager.get_role_config("compiler_rigor_formalization")
                competition_reporter = CompetitionReporter(
                    session_id=store_path.parent.name,
                    run_id=self.proof_context_requesting_run_id or self._resolve_session_id(),
                    primary_route=primary_route or {"provider": "unknown", "model_id": self.model_name},
                    secondaries=self.proof_competition.secondaries,
                )

        active_state = {}
        competition_execution_id = None
        if competition_reporter:
            from uuid import uuid4
            if self._competition_state:
                competition_execution_id = self._competition_state.data.setdefault("execution_id", uuid4().hex)
                await self._competition_state.save()
            else:
                competition_execution_id = uuid4().hex

        async def run_competitor(agent):
            nonlocal active_state, competitor_attempts, competitor_index
            if not self.proof_competition.enabled:
                return await agent.prove_candidate(
                    user_research_prompt=self.raw_user_prompt, source_type="paper",
                    theorem_candidate=candidate, source_content=proof_source_content,
                    max_attempts=5, attempt_callback=_on_attempt_feedback,
                    attempt_start_callback=_on_attempt_started,
                    source_title=self._compiler_source_title(),
                )
            from backend.autonomous.core.proof_competition import fingerprint
            route = (api_client_manager.get_role_config("compiler_rigor_formalization")
                     if competitor_index == 0 else self.proof_competition.secondaries[competitor_index - 1])
            route = route.model_dump(mode="json") if hasattr(route, "model_dump") else route
            route = route or {"provider": "unknown", "model_id": self.model_name}
            key = f"{competitor_index}:{fingerprint(route)}"
            states = self._competition_state.data.setdefault("competitors", {}) if self._competition_state else {}
            # Accepted artifacts survive route edits; never generate another proof
            # merely because post-Lean classification/placement was interrupted.
            if competitor_index == 0:
                for saved_key, saved in states.items():
                    accepted = next((item for item in saved["attempts"] if item.get("success")), None)
                    if accepted:
                        competitor_index = int(saved_key.split(":", 1)[0])
                        active_state = saved
                        if competition_reporter and saved.get("route"):
                            while len(competition_reporter.routes) <= competitor_index:
                                competition_reporter.routes.append(saved["route"])
                            competition_reporter.routes[competitor_index] = saved["route"]
                        recovered = [ProofAttemptFeedback.model_validate(item) for item in saved["attempts"]]
                        competitor_attempts = len(recovered)
                        return True, saved.get("theorem_name", ""), accepted["lean_code"], recovered
            active_state = states.setdefault(key, {"attempts": [], "route": route})
            # Saved Lean workspace failures are not proof attempts: Lean never ran.
            prior = [
                feedback
                for feedback in (
                    ProofAttemptFeedback.model_validate(item) for item in active_state["attempts"]
                )
                if not is_lean_workspace_error_text(feedback.error_output)
            ]
            competitor_attempts = len(prior)
            accepted = next((item for item in prior if item.success), None)
            if accepted:
                return True, active_state.get("theorem_name", ""), accepted.lean_code, prior
            if len(prior) >= 5 or active_state.get("status") in {"unavailable", "blocked"}:
                return False, "", "", prior
            agent.model_attempt_callback = _on_model_attempt_started
            agent.completion_route_callback = _on_completion_route
            result = await agent.prove_candidate(
                user_research_prompt=self.raw_user_prompt,
                source_type="paper",
                theorem_candidate=candidate.model_copy(deep=True),
                source_content=proof_source_content,
                max_attempts=5 - len(prior),
                prior_attempts=prior,
                attempt_callback=_on_attempt_feedback,
                attempt_start_callback=_on_attempt_started,
                source_title=self._compiler_source_title(),
            )
            active_state["theorem_name"] = result[1]
            active_state["attempts"] = [item.model_dump(mode="json") for item in result[3]]
            if self._competition_state:
                await self._competition_state.save()
            return result

        async def report_competitor(status, error_type=None, *, attempt_started=False):
            if active_state:
                active_state["status"] = status
                if self._competition_state:
                    await self._competition_state.save()
            if competition_reporter:
                route = competition_reporter.routes[competitor_index]
                route = route.model_dump(mode="json") if hasattr(route, "model_dump") else route
                await competition_reporter({
                    "execution_id": competition_execution_id,
                    "run_id": competition_reporter.run_id,
                    "source_type": "compiler_rigor", "source_id": self._compiler_source_id(),
                    "theorem_id": candidate.theorem_id,
                    "candidate_fingerprint": fingerprint([candidate.theorem_id, candidate.statement, candidate.formal_sketch]),
                    "competitor_index": competitor_index, "route_revision": fingerprint(route),
                    "status": status, "attempts_consumed": competitor_attempts, "error_type": error_type,
                    "attempt_started": attempt_started,
                    "effective_routes": active_state.get("effective_routes", []),
                    "usage": active_state.get("usage"),
                })

        def _lean_response_summary(feedback: ProofAttemptFeedback) -> str:
            if feedback.success:
                return "Lean 4 response: proof verified."
            error = " ".join((feedback.error_output or "").split())
            if len(error) > 960:
                error = f"{error[:960]}..."
            if error:
                if "timed out after" in error.lower() and "Advanced Settings" not in error:
                    error = f"{error} You can change this timeout in Advanced Settings."
                return f"Lean 4 response: {error} - proof not verified."
            return "Lean 4 response: proof not verified."

        async def _on_completion_route(metadata):
            from backend.autonomous.core.proof_competition_reporting import add_usage, observed_route
            observed = observed_route(metadata)
            routes = active_state.setdefault("effective_routes", [])
            changed = bool(observed and observed not in routes and len(routes) < 100)
            if changed:
                routes.append(observed)
            # Usage of a competitor resumed from before usage was recorded stays unknown.
            if "usage" not in active_state:
                active_state["usage"] = None if active_state.get("attempts") else {}
            if active_state["usage"] is not None and isinstance(metadata.get("usage"), dict):
                active_state["usage"] = add_usage(active_state["usage"], metadata["usage"])
                changed = True
            if changed:
                await report_competitor("running")

        async def _on_model_attempt_started(attempt_number: int, strategy: str) -> None:
            await report_competitor("running", attempt_started=True)

        def _competitor_fields() -> dict:
            """Name the proof model that made an attempt, for Live Activity."""
            if not self.proof_competition.enabled:
                return {}
            model = (self.proof_competition.secondaries[competitor_index - 1].model_id
                     if competitor_index else self.model_name)
            return {"competitor_index": competitor_index,
                    "competitor_id": f"competitor_{competitor_index}",
                    "competitor_model": model}

        async def _on_attempt_started(attempt_number: int, strategy: str) -> None:
            await self._broadcast(
                "proof_attempt_started",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "theorem_id": candidate.theorem_id,
                    "theorem_statement": theorem_statement,
                    "proof_label": proof_label,
                    "attempt": attempt_number,
                    "strategy": strategy,
                    **_competitor_fields(),
                },
            )

        async def _on_attempt_feedback(feedback: ProofAttemptFeedback) -> None:
            nonlocal competitor_attempts
            competitor_attempts += 1
            if active_state:
                active_state["attempts"].append(feedback.model_dump(mode="json"))
                if self._competition_state:
                    await self._competition_state.save()
            await report_competitor("success" if feedback.success else "running")
            event = "proof_lean_accepted" if feedback.success else "proof_attempt_failed"
            await self._broadcast(
                event,
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "theorem_id": candidate.theorem_id,
                    "theorem_statement": theorem_statement,
                    "proof_label": proof_label,
                    "attempt": feedback.attempt,
                    "strategy": feedback.strategy,
                    "error_output": feedback.error_output[:500] if feedback.error_output else "",
                    "lean_response": _lean_response_summary(feedback),
                    "proof_verified": feedback.success,
                    **_competitor_fields(),
                },
            )

        await self._broadcast(
            "proof_check_started",
            {
                "source_type": "compiler_rigor",
                "source_id": self._compiler_source_id(),
                "trigger": "rigor_loop",
            },
        )

        try:
            success, theorem_name, lean_code, attempts = await run_competitor(formalizer)
        except Exception as exc:
            if (
                isinstance(exc, LeanWorkspaceRepairRequiredError)
                or self.proof_competition.enabled
                or _is_rigor_model_call_failure(exc)
            ):
                raise
            logger.error("Rigor formalization raised (%s); declining cycle", exc, exc_info=True)
            await self._broadcast(
                "proof_check_complete",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "verified_count": 0,
                    "had_error": True,
                    "message": f"formalization error: {exc}",
                },
            )
            return None

        primary_attempts = attempts
        await report_competitor("success" if success else ("exhausted" if len(attempts) >= 5 else "blocked"))
        if not success and len(attempts) >= 5 and self.proof_competition.enabled:
            # Only completed proof-attempt exhaustion authorizes fallback. In particular,
            # context failures are not competitive losses (Lean workspace failures raise).
            primary_error = str(attempts[-1].error_output or "")
            if MANDATORY_FULL_SOURCE_CONTEXT_OVERFLOW_PREFIX.upper() not in primary_error.upper():
                for index, route in enumerate(self.proof_competition.secondaries, start=1):
                    competitor_index = index
                    competitor_attempts = 0
                    if index in self._unavailable_proof_competitors:
                        continue
                    role_id = f"compiler_rigor_secondary_{self._standalone_session_id}_{index}"
                    api_client_manager.configure_role(role_id, ModelConfig(
                        model_id=route.model_id,
                        provider=route.provider,
                        openrouter_provider=route.openrouter_provider,
                        openrouter_reasoning_effort=route.openrouter_reasoning_effort,
                        lm_studio_fallback_id=route.lm_studio_fallback_id,
                        context_window=route.context_window,
                        max_output_tokens=route.max_output_tokens,
                        supercharge_enabled=route.supercharge_enabled,
                        supercharge_acceptance_depth=route.supercharge_acceptance_depth,
                        temperature=route.temperature,
                        max_call_seconds=route.max_call_seconds,
                    ))
                    secondary = ProofFormalizationAgent(
                        model_id=route.model_id,
                        context_window=route.context_window,
                        max_output_tokens=route.max_output_tokens,
                        role_id=role_id,
                        strict_execution_errors=True,
                    )
                    try:
                        success, theorem_name, lean_code, attempts = await run_competitor(secondary)
                    except Exception as exc:
                        from backend.autonomous.core.proof_competition import secondary_provider_failure
                        if isinstance(exc, LeanWorkspaceRepairRequiredError) or not (
                            secondary_provider_failure(exc)
                            or type(exc).__name__ == "ProofFormalizationContextOverflowError"
                        ):
                            raise
                        self._unavailable_proof_competitors.add(index)
                        await report_competitor("unavailable", type(exc).__name__)
                        await self._broadcast("proof_competition_unavailable", merge_route_identity({
                            "source_type": "compiler_rigor",
                            "source_id": self._compiler_source_id(),
                            "competitor_index": index,
                            "configured_model": route.model_id,
                            "configured_provider": route.provider,
                            "message": "Secondary proof model unavailable; research continues.",
                        }, api_client_manager.route_identity_for_role(
                            role_id,
                            # Proof competition is only enabled for Autonomous-owned compilers.
                            workflow_mode="autonomous",
                            error=exc,
                        )))
                        continue
                    await report_competitor("success" if success else ("exhausted" if len(attempts) >= 5 else "blocked"))
                    if success:
                        break
                    if len(attempts) < 5 or any(
                        feedback.failure_kind == "context_overflow" for feedback in attempts
                    ):
                        self._unavailable_proof_competitors.add(index)
                        await self._broadcast("proof_competition_unavailable", merge_route_identity({
                            "source_type": "compiler_rigor",
                            "source_id": self._compiler_source_id(),
                            "competitor_index": index,
                            "configured_model": route.model_id,
                            "configured_provider": route.provider,
                            "message": "Secondary proof model interrupted; research continues.",
                        }, api_client_manager.route_identity_for_role(
                            role_id,
                            workflow_mode="autonomous",
                        )))
                        attempts = []

        if not success:
            # Durable discovery hints remain primary-owned, never another route's feedback.
            attempts = primary_attempts
            last_feedback = attempts[-1] if attempts else None
            last_error = last_feedback.error_output if last_feedback else ""
            if MANDATORY_FULL_SOURCE_CONTEXT_OVERFLOW_PREFIX.lower() in last_error.lower():
                from backend.autonomous.agents.proof_formalization_agent import (
                    ProofFormalizationContextOverflowError,
                )

                raise ProofFormalizationContextOverflowError(last_feedback)
            # Record as an open proof target so the next rigor cycle's
            # discovery step can optionally retry it.
            try:
                error_summary = attempts[-1].error_output if attempts else ""
                await self.proof_database.record_failed_candidate(
                    source_brainstorm_id=self._compiler_source_id(),
                    theorem_candidate=candidate,
                    error_summary=error_summary[:2000] if error_summary else "No Lean diagnostics captured.",
                )
            except Exception as exc:
                logger.debug("record_failed_candidate failed: %s", exc)

            await self._broadcast(
                "proof_check_complete",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "verified_count": 0,
                    "message": "5 Lean 4 attempts failed",
                },
            )
            return None

        if competition_reporter:
            self._competition_reporter = competition_reporter
            winner_route = competition_reporter.routes[competitor_index]
            winner_route = winner_route.model_dump(mode="json") if hasattr(winner_route, "model_dump") else winner_route
            self._competition_winner_event = {
                "execution_id": competition_execution_id,
                "run_id": competition_reporter.run_id,
                "source_type": "compiler_rigor", "source_id": self._compiler_source_id(),
                "candidate_fingerprint": fingerprint([candidate.theorem_id, candidate.statement, candidate.formal_sketch]),
                "competitor_index": competitor_index, "route_revision": fingerprint(winner_route),
            }
        integrity = await validate_full_lean_proof_integrity(
            user_prompt=self.raw_user_prompt,
            theorem_statement=theorem_statement,
            formal_sketch=candidate.formal_sketch,
            lean_code=lean_code,
            source_excerpt=candidate.source_excerpt or proof_source_content,
            allowed_baseline="",
            validator_model=self.validator_model,
            validator_context=self.validator_context_window,
            validator_max_tokens=self.validator_max_tokens,
            task_id=f"{self.get_current_task_id()}_integrity",
            role_id="compiler_rigor_novelty",
            require_statement_alignment=True,
        )
        if not integrity.valid:
            try:
                await self.proof_database.record_failed_candidate(
                    source_brainstorm_id=self._compiler_source_id(),
                    theorem_candidate=candidate,
                    error_summary=integrity.reason[:2000],
                )
            except Exception as exc:
                logger.debug("record_failed_candidate failed after integrity rejection: %s", exc)
            # Lean accepted it, but it is not a proof: never a benchmark win.
            if competition_reporter:
                await competition_reporter.integrity_rejected(
                    winner=self._competition_winner_event, category=integrity.category,
                )
            await self._broadcast(
                "proof_integrity_rejected",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "theorem_id": candidate.theorem_id,
                    "theorem_statement": theorem_statement,
                    "category": integrity.category,
                    "reason": integrity.reason,
                },
            )
            await self._broadcast(
                "proof_check_complete",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "verified_count": 0,
                    "message": "Lean proof failed post-verification integrity checks",
                },
            )
            return None

        return theorem_name, lean_code, attempts, integrity

    # --------------------------------------------------------- stage 3

    async def _step_assess_novelty_and_store(
        self,
        *,
        theorem_statement: str,
        theorem_name: str,
        lean_code: str,
        formal_sketch: str,
        attempts: List[ProofAttemptFeedback],
        verification_notes: str,
    ) -> Optional[tuple]:
        """Classify the verified proof and persist it via proof_database.

        Returns (is_novel, novelty_reasoning, stored_record, duplicate).
        """
        task_id = f"{self.get_current_task_id()}_novelty"
        self.task_sequence += 1

        try:
            # Lazy import avoids an early-load cycle through autonomous.core.
            from backend.autonomous.core.proof_registration import register_verified_lean_proof

            registration = await register_verified_lean_proof(
                proof_database=self.proof_database,
                user_prompt=self.raw_user_prompt,
                theorem_statement=theorem_statement,
                lean_code=lean_code,
                validator_model=self.validator_model,
                validator_context=self.validator_context_window,
                validator_max_tokens=self.validator_max_tokens,
                task_id=task_id,
                role_id="compiler_rigor_novelty",
                source_type="paper",
                source_id=self._compiler_source_id(),
                source_title=self._compiler_source_title(),
                **({"theorem_id": self._competition_state.data.get("candidate", {}).get("theorem_id", ""),
                    "run_id": self._competition_state.identity["run_id"]} if self._competition_state else {}),
                theorem_name=theorem_name,
                formal_sketch=formal_sketch,
                solver="Lean 4",
                verification_notes=verification_notes,
                attempt_count=len(attempts),
                attempts=list(attempts),
                compile_receipt=attempts[-1].compile_receipt if attempts else None,
                broadcast_fn=self.websocket_broadcaster,
                base_event={
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "source_title": self._compiler_source_title(),
                    "trigger": "rigor_loop",
                },
            )
            stored = registration.record
            return stored.novel, stored.novelty_reasoning, stored, registration.duplicate
        except Exception as exc:
            if _is_rigor_model_call_failure(exc):
                raise
            logger.warning("Novelty assessment failed; rigor proof will not be stored: %s", exc)
            await self._broadcast(
                "proof_check_complete",
                {
                    "source_type": "compiler_rigor",
                    "source_id": self._compiler_source_id(),
                    "verified_count": 0,
                    "had_error": True,
                    "message": f"novelty validation failed: {exc}",
                },
            )
            return None

    # --------------------------------------------------------- stage 4

    async def _step_initial_placement(
        self,
        *,
        proof_id: str,
        theorem_statement: str,
        theorem_name: str,
        lean_code: str,
        is_novel: bool,
    ) -> Optional[CompilerSubmission]:
        """Produce the attempt-1 placement submission.

        Returns None when the submitter refuses a legal placement on attempt 1.
        The coordinator treats a None attempt-1 submission the same way it
        treats a double rejection: appendix fallback + acceptance counter.
        """
        return await self._build_placement_submission(
            proof_id=proof_id,
            theorem_statement=theorem_statement,
            theorem_name=theorem_name,
            lean_code=lean_code,
            is_novel=is_novel,
            placement_attempt=1,
            validator_rejection_feedback="",
        )

    async def submit_rigor_placement_retry(
        self,
        prior: RigorTheoremResult,
        validator_feedback: str,
    ) -> Optional[CompilerSubmission]:
        """Produce the attempt-2 placement submission, with validator feedback."""
        return await self._build_placement_submission(
            proof_id=prior.proof_id,
            theorem_statement=prior.theorem_statement,
            theorem_name=prior.theorem_name,
            lean_code=prior.lean_code,
            is_novel=prior.is_novel,
            placement_attempt=2,
            validator_rejection_feedback=validator_feedback or "",
        )

    async def _build_placement_submission(
        self,
        *,
        proof_id: str,
        theorem_statement: str,
        theorem_name: str,
        lean_code: str,
        is_novel: bool,
        placement_attempt: int,
        validator_rejection_feedback: str,
    ) -> Optional[CompilerSubmission]:
        current_outline = await outline_memory.get_outline()
        current_paper_raw = await paper_memory.get_paper()
        current_paper = _strip_paper_markers_for_llm(current_paper_raw)
        rejection_entries = await compiler_rejection_log.get_rejection_entries(limit=5)

        async def assemble_placement(selected, evidence=""):
            return await build_rigor_placement_prompt(
                user_prompt=self.user_prompt,
                current_outline=current_outline,
                current_paper=current_paper,
                rag_evidence=evidence,
                theorem_statement=theorem_statement,
                lean_code=lean_code,
                proof_id=proof_id,
                placement_attempt=placement_attempt,
                validator_rejection_feedback=validator_rejection_feedback,
                rejection_history=compiler_rejection_log.render_rejections(selected),
            )

        max_allowed = rag_config.get_available_input_tokens(
            self.context_window, self.max_output_tokens
        )
        base_fit = await fit_prompt_with_feedback_async(
            rejection_entries,
            build_prompt=assemble_placement,
            available_tokens=max_allowed,
        )
        base_prompt = base_fit.prompt
        visible_rejections = base_fit.retained_entries
        mandatory_tokens = count_tokens(base_prompt)
        query_seed = (theorem_statement + " " + current_paper[-1500:]).strip()
        rag_evidence = await self._build_rigor_rag_context(
            query_seed=query_seed,
            reserved_tokens=mandatory_tokens,
        )

        prompt = await assemble_placement(visible_rejections, rag_evidence)
        from backend.shared.solution_path.integration import with_budgeted_solver_plan
        prompt = with_budgeted_solver_plan(
            prompt,
            getattr(self, "solution_path_manager", None),
            self.available_input_tokens,
        )

        if count_tokens(prompt) > max_allowed:
            logger.warning("Rigor placement prompt too large; retrying without RAG evidence")
            prompt = base_prompt

        try:
            reply = await self._call_llm_and_parse(
                prompt=prompt,
                task_label=f"rigor_placement_{placement_attempt}",
                provider_overflow_rebuild=(
                    (lambda: assemble_placement(visible_rejections[1:], ""))
                    if len(visible_rejections) > 1
                    else None
                ),
            )
        except ModelOutputContractError as exc:
            # No legal placement this attempt; the coordinator's defined
            # appendix fallback preserves the verified theorem.
            logger.warning(
                "Rigor placement attempt %s: reply broke its JSON contract after one retry: %s",
                placement_attempt,
                exc,
            )
            return None
        if reply is None:
            return None
        data = reply.data
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            return None
        if not data.get("proceed", True):
            logger.info(
                "Rigor placement attempt %s: submitter refused a legal placement",
                placement_attempt,
            )
            return None

        new_string = _normalize_string_field(data.get("new_string", ""))
        old_string = _normalize_string_field(data.get("old_string", ""))
        if not new_string or not old_string:
            logger.info(
                "Rigor placement attempt %s: missing old_string or new_string",
                placement_attempt,
            )
            return None

        operation = data.get("operation", "insert_after")
        if operation not in ("replace", "insert_after"):
            operation = "insert_after"

        await self._publish_rigor_repairs(reply)
        submission = CompilerSubmission(
            submission_id=str(uuid.uuid4()),
            mode="rigor",
            content=new_string,
            operation=operation,
            old_string=old_string,
            new_string=new_string,
            reasoning=str(data.get("reasoning", "")),
            metadata={
                "rigor_mode": "lean_placement",
                "lean_proof_id": proof_id,
                "lean_code": lean_code,
                "theorem_statement": theorem_statement,
                "theorem_name": theorem_name,
                "is_novel": is_novel,
                "placement_attempt": placement_attempt,
                "validator_rejection_feedback": validator_rejection_feedback,
            },
        )
        return submission

    # -------------------------------------------------------- llm helper

    async def _call_llm_and_parse(
        self,
        *,
        prompt: str,
        task_label: str,
        provider_overflow_rebuild: Optional[Callable[[], Awaitable[str]]] = None,
        schema: Optional[ObjectSchema] = None,
        validate: Optional[Callable[[Any], Any]] = None,
        wolfram_use: str = "",
    ) -> Optional[_RigorReply]:
        """Send `prompt` to the Rigor & Proofs model and return the parsed reply.

        On an empty, unparseable, or ``validate``-refused reply, issues a single
        conversational retry that feeds the failed output back with a
        JSON-escape-rules reminder; if that also fails, raises
        ``ModelOutputContractError``. ``schema`` enables guarded key-label
        recovery; ``validate`` may raise ``ModelOutputContractError`` and
        returns the accepted data. Applied normalizations are returned
        unpublished: the caller publishes them with ``_publish_rigor_repairs``
        once its own checks accept the reply.
        """
        task_id = self.get_current_task_id()
        self.task_sequence += 1

        # LM Studio cache warmup (silent no-op for OpenRouter)
        try:
            await lm_studio_client.cache_model_load_config(
                self.model_name,
                {"context_length": self.context_window, "model_path": self.model_name},
            )
        except Exception as exc:
            logger.debug("LM Studio cache warmup skipped for Rigor & Proofs Submitter: %s", exc)

        if self.task_tracking_callback:
            self.task_tracking_callback("started", task_id)

        try:
            try:
                response = await api_client_manager.generate_completion(
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_output_tokens,
                    _moto_context_shed_pending=provider_overflow_rebuild is not None,
                    _moto_wolfram_use=wolfram_use,
                )
            except ProviderContextLengthError:
                if provider_overflow_rebuild is None:
                    raise
                # Drop the oldest rejection entry and RAG evidence once; this
                # rebuilt prompt is the last projection, so its own context
                # rejection propagates.
                prompt = await provider_overflow_rebuild()
                response = await api_client_manager.generate_completion(
                    task_id=task_id,
                    role_id=self.role_id,
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_output_tokens,
                    _moto_context_shed_pending=False,
                    _moto_wolfram_use=wolfram_use,
                )
        except Exception as exc:
            if _is_rigor_model_call_failure(exc):
                raise
            logger.error("Rigor & Proofs LLM call failed (%s): %s", task_label, exc)
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return None

        if not response or not response.get("choices") or not response["choices"][0].get("message"):
            logger.error("Rigor & Proofs LLM returned empty response (%s)", task_label)
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return None

        message = response["choices"][0]["message"]
        llm_output = extract_message_text(message)

        try:
            parsed = self._parse_rigor_reply(
                llm_output, schema=schema, validate=validate, task_id=task_id
            )
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)
            return parsed
        except ModelOutputContractError as parse_error_value:
            parse_error = parse_error_value
            logger.info(
                "Rigor & Proofs Submitter (%s): initial JSON parse failed, attempting one retry: %s",
                task_label,
                parse_error,
            )

        # Single conversational retry with a JSON-escape reminder
        retry_prompt = (
            "Your previous response could not be parsed as valid JSON.\n\n"
            f"PARSE ERROR: {parse_error}\n\n"
            "JSON ESCAPING RULES FOR LaTeX:\n"
            "1. Every backslash in content needs ONE extra escape in JSON "
            "(write \\\\mathbb{Z} not \\mathbb{Z}).\n"
            "2. Escape double quotes inside strings as \\\".\n"
            "3. Newlines: \\n (not \\\\n).\n"
            "4. Do not include any system-managed bracket markers.\n\n"
            "Please respond again with ONLY the JSON object, no markdown."
        )

        try:
            truncated_preview = sanitize_model_output_for_retry_context(llm_output, max_chars=2000)
            retry_messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": truncated_preview},
                {"role": "user", "content": retry_prompt},
            ]
            max_input_tokens = rag_config.get_available_input_tokens(
                self.context_window,
                self.max_output_tokens,
            )
            if sum(count_tokens(str(message.get("content") or "")) for message in retry_messages) > max_input_tokens:
                retry_messages[1]["content"] = "[failed output omitted because retry context would exceed the model input budget]"
            if sum(count_tokens(str(message.get("content") or "")) for message in retry_messages) > max_input_tokens:
                raise ValueError(
                    f"Rigor & Proofs retry prompt exceeds context limit for {task_label}; "
                    "the original prompt is already at the configured model budget."
                )
            retry_response = await api_client_manager.generate_completion(
                task_id=f"{task_id}_retry",
                role_id=self.role_id,
                model=self.model_name,
                messages=retry_messages,
                max_tokens=self.max_output_tokens,
            )
            parsed = self._parse_rigor_reply(
                _response_text(retry_response),
                schema=schema,
                validate=validate,
                task_id=f"{task_id}_retry",
            )
            logger.info("Rigor & Proofs Submitter (%s): retry succeeded", task_label)
            return parsed
        except ModelOutputContractError as retry_error:
            logger.warning(
                "Rigor & Proofs Submitter (%s): retry failed: %s", task_label, retry_error
            )
            raise
        finally:
            if self.task_tracking_callback:
                self.task_tracking_callback("completed", task_id)

    def _parse_rigor_reply(
        self,
        llm_output: str,
        *,
        schema: Optional[ObjectSchema],
        validate: Optional[Callable[[Any], Any]],
        task_id: str,
    ) -> _RigorReply:
        """Parse one reply, recover keys against ``schema``, then ``validate``.

        The applied repairs are returned, not published.
        """
        if not llm_output.strip():
            raise ModelOutputContractError(
                "The response was empty", role=self.role_id, stage="syntax"
            )
        repairs: list = []
        try:
            parsed = parse_json(llm_output, repairs=repairs)
        except Exception as exc:
            raise ModelOutputContractError.syntax(exc, role=self.role_id) from exc
        if schema is not None:
            parsed, key_repairs = recover_key_labels(parsed, schema)
            repairs.extend(key_repairs)
        if validate is not None:
            parsed = validate(parsed)
        return _RigorReply(data=parsed, repairs=tuple(repairs), task_id=task_id)

    async def _publish_rigor_repairs(self, reply: _RigorReply) -> None:
        """Publish an accepted reply's normalizations as ``model_output_normalized``."""
        await report_model_output_normalizations(
            self.role_id, reply.repairs, task_id=reply.task_id
        )







