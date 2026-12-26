"""
API Client Manager - Unified manager for routing API calls to OpenRouter or LM Studio.
Handles fallback on credit exhaustion and boost integration.

Supports four boost modes:
1. Boost Next X Calls - Counter-based, applies to next X API calls
2. Category Boost - Role-based, boosts all calls for specific role categories
3. Always Prefer Boost - Tries boost for every call, falls back on failure
4. Per-task Toggle - Task ID based (legacy)
"""
import asyncio
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from typing import Dict, Any, Awaitable, List, Optional, Callable, Tuple

import httpx

from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.openrouter_client import (
    OpenRouterClient, 
    openrouter_sampling_metadata,
    sampling_metadata_load_in_flight,
    CreditExhaustionError,
    OpenRouterPrivacyPolicyError,
    RateLimitError,
    FreeModelExhaustedError,
    OpenRouterInvalidResponseError,
    OpenRouterNoEndpointsError,
    OpenRouterRateLimitedError,
    OpenRouterUsageLimitError,
    OPENROUTER_FREE_TIER_LABEL,
    is_openrouter_free_model,
    openrouter_free_tier_resets_at,
    openrouter_offers_tools,
    sanitize_provider_error_text,
)
from backend.shared.openai_codex_client import (
    OpenAICodexAuthError,
    OpenAICodexError,
    OpenAICodexRequestError,
    OpenAICodexUntimedUsageLimitError,
    OAuthUsageLimitError,
    openai_codex_client,
)
from backend.shared.subscription_providers.errors import (
    SubscriptionEntitlementError,
    SubscriptionParameterRejectedError,
    SubscriptionProviderError,
    SubscriptionUsageLimitError,
)
from backend.shared.subscription_providers.metadata import (
    CLOUD_PROVIDER_IDS,
    CLOUD_PROVIDERS,
    cloud_provider_label,
    split_local_fallback,
    temperature_unsupported_reason,
)
from backend.shared.role_temperature import UNIVERSAL_TEMPERATURE_ANCHOR, spread_temperature
from backend.shared.subscription_providers.registry import get_api_key_subscription_client, vllm_client
from backend.shared.xai_grok_client import (
    XAIGrokError,
    XAIGrokSpendingLimitError,
    XAIGrokUsageLimitError,
    xai_grok_client,
)
from backend.shared.background_call_scope import current_background_service
from backend.shared.boost_manager import boost_manager
from backend.shared.boost_logger import boost_logger
from backend.shared.config import rag_config, system_config
from backend.shared.fastembed_provider import FASTEMBED_MODEL_NAME, FastEmbedProvider
from backend.shared.free_model_manager import free_model_manager
from backend.shared.json_parser import sanitize_model_output_for_retry_context
from backend.shared.activity import normalize_activity_payload
from backend.shared.log_redaction import redact_log_text
from backend.shared.model_output_contract import (
    MODEL_OUTPUT_CONTRACT_FAILED_EVENT,
    ModelOutputContractError,
    contract_retry_delay_seconds,
    report_model_output_normalizations,
    wait_after_repeated_contract_failure,
)
from backend.shared.models import ModelConfig
from backend.shared.model_error_utils import (
    is_provider_context_length_error,
    is_retryable_model_output_error,
    is_transient_model_call_error,
)
from backend.shared.provider_notification_store import record_provider_notification
from backend.shared.provider_recovery.events import canonical_recovery_event
from backend.shared.provider_recovery.runtime import provider_recovery_runtime
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRepairRequiredError,
    ProviderRouteError,
    ProviderRouteIdentity,
)
from backend.shared.provider_route_identity import (
    ROUTE_IDENTITY_FIELD_NAMES,
    VALID_WORKFLOW_MODES,
    is_model_provider,
    is_placeholder_provider,
    merge_route_identity,
    provider_label as provider_display_label,
    route_identity_fields,
    route_identity_from_error,
    with_route_identity,
)
from backend.shared.proof_search.assistant_coordinator import assistant_proof_search_coordinator
from backend.shared.proof_search.assistant_models import AssistantTargetSnapshot
from backend.shared.reasoning_effort_ladder import (
    effort_rank,
    is_auto_effort,
    next_lower_effort,
    sent_reasoning_effort,
)
from backend.shared.response_extraction import (
    choice_hit_output_limit,
    drop_unfinished_thinking,
    extract_response_text,
)
from backend.shared import chat_log_recorder as chat_logs
from backend.shared.token_calibration import normalize_model_key, token_calibration
from backend.shared.token_tracker import token_tracker
from backend.shared.wolfram_tool import (
    WOLFRAM_MAX_CALLS_PER_SUBMISSION,
    WOLFRAM_ROLE_TOOL_SCHEMA,
    WOLFRAM_TOOL_USED_EVENT,
    WOLFRAM_USES,
    WolframContextFull,
    WolframFinalizationError,
    run_wolfram_tool_loop,
    with_wolfram_guidance,
    wolfram_conversation_text,
    wolfram_tool_available,
)
from backend.shared.master_proof_context import (
    ASSISTANT_MEMORY_END,
    ASSISTANT_MEMORY_START,
    RETRIEVAL_EVIDENCE_TOKENS,
    inline_full_proofs,
    parse_expansion_request,
)
from backend.shared.master_proof_expansion import (
    ExpansionCall,
    offers_proof_expansion,
    resolve_proof_expansions,
    retrieve_context_evidence,
)
from backend.shared.prompt_feedback_budget import fit_prompt_with_feedback
from backend.shared.supercharge import (
    SUPERCHARGE_MAX_FEEDBACK_ENTRIES,
    SuperchargeRejection,
    bounded_feedback as bounded_supercharge_feedback,
    build_step_instruction as build_supercharge_step_instruction,
    build_validation_prompt as build_supercharge_validation_prompt,
    build_validation_retry_prompt as build_supercharge_validation_retry_prompt,
    is_keep_request as is_supercharge_keep_request,
    newest_feedback as newest_supercharge_feedback,
    render_task_messages as render_supercharge_task_messages,
    shorten_task_text as shorten_supercharge_task_text,
    without_assistant_memory as supercharge_without_assistant_memory,
    normalize_acceptance_depth as normalize_supercharge_acceptance_depth,
    parse_validation as parse_supercharge_validation,
    supercharge_validator_candidates,
    visible_answer as visible_supercharge_answer,
)
from backend.shared.utils import count_tokens
from backend.shared.workflow_start_guard import workflow_start_guard

logger = logging.getLogger(__name__)


OAUTH_LIVE_ERROR_MAX_CHARS = 1800
# Embedding spaces ("<provider>:<model>"): one RAG index holds vectors from one space only.
EMBEDDING_SPACE_LM_STUDIO = "lm_studio"
EMBEDDING_SPACE_VLLM = "vllm"
EMBEDDING_SPACE_OPENROUTER = "openrouter"
EMBEDDING_SPACE_FASTEMBED = "fastembed"
# An index already built from LM Studio vectors retries LM Studio (about 45 s of
# backoff, enough for a just-in-time model reload) instead of switching models.
PINNED_LM_STUDIO_EMBEDDING_ATTEMPTS = 8
# The same budget for an index built from vLLM vectors (a restarting server).
PINNED_VLLM_EMBEDDING_ATTEMPTS = 8
_TRUNCATION_SUFFIX = "..."
_HARD_CODEX_REQUEST_ERROR_MARKERS = (
    "authentication failed",
    "authorization failed",
    "entitlement",
    "forbidden",
    "invalid model",
    "invalid_model",
    "model is not available",
    "model not found",
    "no access to model",
    "not entitled",
    "permission denied",
    "subscription is required",
    "unsupported model",
)
_HARD_CODEX_ERROR_CODES = {
    "authentication_error",
    "authorization_error",
    "context_length_exceeded",
    "entitlement_required",
    "invalid_api_key",
    "invalid_model",
    "invalid_request_error",
    "model_not_found",
    "not_entitled",
    "permission_denied",
    "subscription_required",
    "unsupported_model",
}
_RETRYABLE_CODEX_FAILURE_KINDS = {
    "empty_response",
    "empty_stream",
    "invalid_terminal_state",
    "terminal_missing",
    "stream_rejected",
    "transient_http_exhausted",
    "transient_stream_exhausted",
    "transport_exhausted",
}
_RETRYABLE_CODEX_HTTP_STATUSES = {
    408,
    409,
    425,
    429,
    500,
    502,
    503,
    504,
    520,
    521,
    522,
    523,
    524,
}


def _is_retryable_codex_completion_error(error: Exception) -> bool:
    """Retry ambiguous Codex completion rejections unless they are definitively hard."""
    if isinstance(error, OpenAICodexAuthError):
        return False
    if not isinstance(error, OpenAICodexRequestError):
        return False
    if is_provider_context_length_error(error):
        return False
    error_code = str(getattr(error, "error_code", "") or "").strip().lower()
    if error_code in _HARD_CODEX_ERROR_CODES:
        return False
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        if int(status_code) in _RETRYABLE_CODEX_HTTP_STATUSES:
            return True
        if 400 <= int(status_code) < 500:
            return False
    failure_kind = str(getattr(error, "failure_kind", "") or "").strip().lower()
    if failure_kind in _RETRYABLE_CODEX_FAILURE_KINDS:
        return True
    message = str(error or "").lower()
    return not any(marker in message for marker in _HARD_CODEX_REQUEST_ERROR_MARKERS)


def _active_notification_workflow_mode() -> str:
    return {
        "manual_aggregator": "aggregator",
        "manual_compiler": "compiler",
        "manual_compiler_proof_only": "manual_proof_check",
        "autonomous": "autonomous",
        "leanoj": "leanoj",
    }.get(str(workflow_start_guard.active_owner or ""), "")


def _manual_proof_role_workflow_mode(role: str) -> str:
    """Return the workflow a manual proof-check role belongs to, or ``""``.

    Manual proof checks run beside whichever workflow owns the session, so their
    roles name their own workflow: the ``manual_proof_*`` pseudo-roles and the
    stage roles built with a ``manual_{source_type}`` suffix. The compiler
    saved-paper check (``..._compiler_manual_paper``) is labelled compiler, as
    ``ProofVerificationStage`` labels its ``manual_compiler_save`` trigger.
    """
    if role.startswith("manual_proof_"):
        return "manual_proof_check"
    if role.startswith("autonomous_proof_") and "_manual_" in role:
        return "compiler" if "_compiler_manual_paper" in role else "manual_proof_check"
    return ""


def _retry_workflow_mode(role_id: str) -> str:
    role = str(role_id or "").lower()
    manual_proof_mode = _manual_proof_role_workflow_mode(role)
    if manual_proof_mode:
        return manual_proof_mode
    # Auto Top-p Translate runs beside any workflow and names its own mode.
    if role.startswith("translation_"):
        return "translation"
    active_mode = _active_notification_workflow_mode()
    if active_mode:
        return active_mode
    if "leanoj" in role:
        return "leanoj"
    if role.startswith(("comp_", "compiler_")) or "manual_compiler" in role:
        return "compiler"
    if role.startswith(("agg_", "aggregator_")) or "manual_aggregator" in role:
        return "aggregator"
    if "autonomous" in role:
        return "autonomous"
    return ""


# Raw route inputs accepted by route_identity_fields(); composed fields such as
# role_label, host_routing and route_identity are derived, never copied in.
_ROUTE_IDENTITY_INPUT_KEYS = (
    "model",
    "provider",
    "provider_label_text",
    "route_kind",
    "task_id",
    "configured_model",
    "configured_provider",
    "configured_host_provider",
    "upstream_host_provider",
    "auto_fallback_from_host",
    "provider_request_id",
)
# Identity fields that describe one role's call. A provider-wide cooldown payload
# reused for another role drops them before that role's identity is merged.
_ROLE_SCOPED_ROUTE_IDENTITY_KEYS = frozenset(ROUTE_IDENTITY_FIELD_NAMES) - {
    "workflow_mode",
    "role_id",
    "model",
    "provider",
    "provider_label",
}
# Per-event identity of the role that first hit a provider-wide cooldown; a
# reused cooldown payload rebuilds these for the role it is reported for.
_COOLDOWN_EVENT_IDENTITY_KEYS = frozenset({
    "event_id",
    "correlation_id",
    "activity_correlation_id",
    "activity_id",
    "notification_key",
    "id",
    "workflow_mode",
})


def _merge_route_fields(payload: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """Fill missing route identity keys without overriding producer-supplied values.

    A placeholder provider yields to a real one together with its label, and
    ``configured_host_provider`` keeps ``""`` (OpenRouter auto routing) distinct
    from ``None`` (unknown host), so only an absent or ``None`` host is filled.
    """
    merged = merge_route_identity(
        payload,
        {
            key: value
            for key, value in fields.items()
            if key not in ("configured_host_provider", "provider_label")
        },
    )
    provider = fields.get("provider")
    label = fields.get("provider_label")
    if provider and merged.get("provider") == provider:
        if merged.get("provider") != payload.get("provider") or not merged.get("provider_label"):
            merged["provider_label"] = label or provider_display_label(provider)
    elif not provider and label and not merged.get("provider_label"):
        merged["provider_label"] = label
    host = fields.get("configured_host_provider")
    if host is not None and merged.get("configured_host_provider") is None:
        merged["configured_host_provider"] = host
    return merged


def _configured_role_model(config: ModelConfig) -> str:
    """Return the model id a role is configured to call on its own provider."""
    if config.provider == "openrouter":
        return str(config.openrouter_model_id or config.model_id or "")
    return str(config.model_id or "")


def _role_route_model(config: ModelConfig, provider: str) -> str:
    """Return the model a role calls on ``provider``: its own or its local fallback."""
    if provider == config.provider:
        return _configured_role_model(config)
    fallback_provider, fallback_model = split_local_fallback(config.lm_studio_fallback_id)
    return fallback_model if provider == fallback_provider else ""


def _local_fallback_route(fallback_id: Any) -> Tuple[str, str, str, str]:
    """Return (provider, provider label, model, route kind) for a role's local fallback value."""
    provider, model = split_local_fallback(fallback_id)
    if provider == "lm_studio":
        return provider, "LM Studio", model, "fallback"
    return provider, cloud_provider_label(provider), model, f"{provider}_fallback"


def _route_log_host(fields: Dict[str, Any]) -> str:
    """Describe the host of a route for plain-text logs."""
    routing = str(fields.get("host_routing") or "")
    upstream = str(fields.get("effective_host_provider") or "")
    if routing == "pinned":
        return str(fields.get("configured_host_provider") or upstream or "pinned")
    if routing in ("auto", "auto_fallback"):
        return f"{routing} -> {upstream}" if upstream else routing
    return routing or "n/a"


def _redacted_live_error_text(value: Any, max_chars: int = OAUTH_LIVE_ERROR_MAX_CHARS) -> str:
    """Return a redacted one-line provider error that is at most max_chars long."""
    text = redact_log_text(value).strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATION_SUFFIX):
        return text[:max_chars]
    return text[: max_chars - len(_TRUNCATION_SUFFIX)] + _TRUNCATION_SUFFIX


def _extract_error_message_from_json(value: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract (code, message) from common provider error JSON shapes."""
    if not isinstance(value, dict):
        return None, None

    code = value.get("code")
    message = value.get("message")
    if isinstance(message, str) and message.strip():
        return (str(code).strip() if code is not None else None), message.strip()

    for key in ("error", "response"):
        nested = value.get(key)
        if isinstance(nested, dict):
            nested_code, nested_message = _extract_error_message_from_json(nested)
            if nested_message:
                return nested_code or (str(code).strip() if code is not None else None), nested_message

    return (str(code).strip() if code is not None else None), None


_PROVIDER_ERROR_MESSAGE_PREFIXES = tuple(
    prefix
    for provider in CLOUD_PROVIDERS
    for prefix in (f"{provider.label} completion failed:", f"{provider.label} failed:")
)


def provider_live_activity_error_message(error: Exception) -> str:
    """Best-effort visible provider error summary for live activity."""
    raw = str(error)
    start = raw.find("{")
    end = raw.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            parsed = None
        code, message = _extract_error_message_from_json(parsed)
        if message:
            detail = f"{code}: {message}" if code else message
            return _redacted_live_error_text(detail)

    for prefix in _PROVIDER_ERROR_MESSAGE_PREFIXES:
        if raw.startswith(prefix):
            raw = raw[len(prefix):].strip()
            break
    return _redacted_live_error_text(raw)


def _is_provider_context_length_error(error: Exception) -> bool:
    """Return true when the provider rejected the request as too large."""
    detail = provider_live_activity_error_message(error).lower()
    return is_provider_context_length_error(error) or is_provider_context_length_error(Exception(detail))


def _raise_if_caller_sheds_context(
    error: Exception,
    *,
    context_shed_pending: bool,
    provider: str,
    model: str,
) -> bool:
    """Return whether ``error`` is a context rejection, raising it to a caller that can shed.

    A caller that can still shrink its prompt gets the rejection back before any
    local fallback is used; the fallback is kept for the caller's smallest prompt.
    """
    if not _is_provider_context_length_error(error):
        return False
    if context_shed_pending:
        raise _typed_provider_context_error(error, provider=provider, model=model) from error
    return True


def _typed_provider_context_error(
    error: Exception,
    *,
    provider: str,
    model: str,
    route_kind: str = "primary",
) -> ProviderContextLengthError:
    """Create a redacted typed context rejection without replaying provider text."""
    if isinstance(error, ProviderContextLengthError):
        return error.with_route_context(
            role_id=error.route.role_id,
            task_id=error.route.task_id,
            route_kind=route_kind,
        )
    return ProviderContextLengthError(
        f"{provider} rejected the request because its input exceeded the provider context limit.",
        route=ProviderRouteIdentity(
            provider=provider,
            model=model,
            route_kind=route_kind,
        ),
        cause=error,
    )


class RetryableProviderError(RuntimeError):
    """Raised when a provider failure should be retried by the workflow."""

    def __init__(
        self,
        *,
        provider: str,
        provider_label: str,
        role_id: str,
        model: str,
        reason: str,
        message: str,
        retry_after_seconds: Optional[int] = None,
        error_summary: str = "",
        route_kind: str = "",
        task_id: str = "",
        configured_provider: str = "",
        configured_model: str = "",
        configured_host_provider: Optional[str] = None,
        upstream_host_provider: str = "",
        auto_fallback_from_host: str = "",
        provider_request_id: str = "",
    ) -> None:
        self.provider = provider
        self.provider_label = provider_label
        self.role_id = role_id
        self.model = model
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds
        self.error_summary = sanitize_provider_error_text(
            error_summary or message,
            max_chars=1000,
        )
        # Structured route identity for Live Activity only; never part of the
        # exception text, error_summary, or backoff keys.
        self.route_kind = route_kind
        self.task_id = task_id
        self.configured_provider = configured_provider
        self.configured_model = configured_model
        self.configured_host_provider = configured_host_provider
        self.upstream_host_provider = upstream_host_provider
        self.auto_fallback_from_host = auto_fallback_from_host
        self.provider_request_id = provider_request_id
        super().__init__(sanitize_provider_error_text(message, max_chars=1000))


class ProviderCooldownError(RetryableProviderError):
    """Raised when a provider is cooling down until a reported reset time."""

    def __init__(
        self,
        *,
        provider: str,
        provider_label: str,
        role_id: str,
        model: str,
        resets_at: Optional[int],
        resets_in_seconds: Optional[int],
        plan_type: str = "",
        message: str = "",
        **route_identity: Any,
    ) -> None:
        self.resets_at = resets_at
        self.resets_in_seconds = resets_in_seconds
        self.plan_type = plan_type
        base = message or f"{provider_label} usage limit reached"
        if resets_in_seconds is not None:
            base = f"{base}; resets in {resets_in_seconds} seconds"
        super().__init__(
            provider=provider,
            provider_label=provider_label,
            role_id=role_id,
            model=model,
            reason="usage_limit_reached",
            message=base,
            retry_after_seconds=resets_in_seconds,
            **route_identity,
        )


# Compatibility alias for callers that imported the original OAuth-specific name.
OAuthProviderCooldownError = ProviderCooldownError


def _response_shape_for_logging(response: Any) -> str:
    """Summarize an upstream response shape without logging provider/model text."""
    if isinstance(response, dict):
        keys = sorted(str(key) for key in response.keys())
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return (
            f"type=dict, keys={keys}, choices_present={bool(response.get('choices'))}, "
            f"error_present={'error' in response}, usage_keys={sorted(str(key) for key in usage.keys())}"
        )
    if isinstance(response, list):
        return f"type=list, length={len(response)}"
    return f"type={type(response).__name__}"


class APIClientManager:
    """
    Central manager for routing API calls to OpenRouter or LM Studio.
    Handles fallback on credit exhaustion and boost integration.
    """
    CALL_METADATA_KEY = "_moto_call_metadata"
    AUTO_EFFORT_CEILING_LIMIT = 512
    # Resends with the answer-sooner note once a cut-off reply's effort cannot be
    # lowered: None means no limit (each resend is a full model call; Stop ends it).
    OUTPUT_CUT_OFF_NOTE_RETRIES: Optional[int] = None
    # Added to every resend of a request whose reply ran out of output before any answer.
    OUTPUT_CUT_OFF_RETRY_NOTE = (
        "NOTE FROM MOTO: Your previous reply to this exact request used up its whole output "
        "length limit before writing any answer, so it was lost. Spend less of your output on "
        "reasoning this time and reach your final answer sooner, leaving enough room to write "
        "the complete answer in the required format."
    )
    # A Supercharge Validator prompt never shows less of the role's task than this.
    SUPERCHARGE_MIN_TASK_CHARS = 2000
    # Below this many tokens of room, moving Assistant memory to retrieval is not tried.
    ASSISTANT_MEMORY_MIN_RETRIEVAL_TOKENS = 300
    # Assistant memory is optional: it never fills the last part of a role's budget,
    # since MOTO's token count can run below the provider's.
    ASSISTANT_MEMORY_MARGIN_RATIO = 0.05
    ASSISTANT_MEMORY_MIN_MARGIN_TOKENS = 1000
    # Moving Assistant memory to retrieval never holds up a role call longer than this.
    ASSISTANT_MEMORY_RETRIEVAL_TIMEOUT_SECONDS = 30.0
    ASSISTANT_MEMORY_RETRIEVAL_CACHE_LIMIT = 32
    # A retrieval that gave nothing (or timed out) is not tried again for this long.
    ASSISTANT_MEMORY_RETRIEVAL_FAILURE_SECONDS = 300.0
    # Share of a role's budget a tool conversation's first message leaves free for
    # its later tool turns when proofs are shown in full there.
    TOOL_CONVERSATION_HEADROOM_RATIO = 0.25
    ASSISTANT_MEMORY_MAX_TARGET_CHARS = 8000
    ASSISTANT_MEMORY_SUMMARY_CHARS = 1800
    ASSISTANT_MEMORY_SECTION_BOUNDARIES = (
        "USER PROMPT",
        "USER'S RESEARCH PROMPT",
        "USER RESEARCH PROMPT",
        "ORIGINAL USER PROMPT",
        "RESEARCH PROMPT",
        "RESEARCH GOAL",
        "USER GOAL",
        "HIGH-LEVEL RESEARCH PROMPT",
        "CURRENT BRAINSTORM TOPIC",
        "BRAINSTORM TOPIC",
        "TOPIC PROMPT",
        "CURRENT TOPIC",
        "LEANOJ PROBLEM",
        "PROBLEM",
        "YOUR TASK",
        "WRITING GOAL",
        "CURRENT PHASE",
        "PAPER TITLE",
        "THEOREM CANDIDATE",
        "TARGET THEOREM",
        "CURRENT OUTLINE",
        "OUTLINE",
        "VOLUME ORGANIZATION",
        "CURRENT DOCUMENT PROGRESS",
        "CURRENT PAPER",
        "MASTER PROOF",
        "LEAN TEMPLATE",
        "CURRENT PROOF DRAFT",
        "SOURCE CONTENT",
        "CURRENT ACCEPTED SUBMISSIONS DATABASE",
        "ACCEPTED SUBMISSIONS",
        "BRAINSTORM SUMMARY",
        "VERIFIED PROOF SUMMARIES",
        "DIRECT PROOF CONTEXT",
        "SHARED TRAINING",
        "LOCAL TRAINING",
        "REJECTION LOG",
        "RETRIEVED EVIDENCE",
        "REJECTION FEEDBACK",
        "RECENT REJECTIONS",
        "FAILED ATTEMPTS",
        "LEAN ERRORS",
        "EXECUTION FEEDBACK",
    )
    
    def __init__(self):
        self._openrouter_client: Optional[OpenRouterClient] = None
        self._openrouter_api_key: Optional[str] = None
        # Long-lived client for the shared OpenRouter sampling-metadata load when
        # no global key exists and only a Boost override key does.
        self._sampling_metadata_client: Optional[OpenRouterClient] = None
        self._fastembed_provider: Optional[FastEmbedProvider] = None
        
        # Track which roles have fallen back to LM Studio
        # Format: {role_id: "openrouter" | "lm_studio"}
        self._role_fallback_state: Dict[str, str] = {}
        
        # Track model configurations per role
        # Format: {role_id: ModelConfig}
        self._role_model_configs: Dict[str, ModelConfig] = {}
        
        # WebSocket broadcaster
        self._broadcast_callback: Optional[Callable] = None
        
        # Model tracking callback for Tier 3
        # Called after each successful API call with the model ID used
        # Signature: async callback(model_id: str)
        self._model_tracking_callback: Optional[Callable] = None
        
        # API logger callback. Workflows can override this to add namespace-specific
        # metadata; otherwise the manager still logs every model call by default.
        # Signature: async callback(task_id, role_id, model, provider, prompt, response,
        #                           tokens_used, duration_ms, success, error, phase)
        self._autonomous_logger_callback: Optional[Callable] = self._default_api_logger_callback
        
        # Current autonomous phase (set by autonomous coordinator)
        self._current_autonomous_phase: str = "unknown"
        
        # Track roles that have already broadcast fallback_failed (prevent GUI log spam)
        self._fallback_failed_notified: set = set()

        # Track provider-wide usage-limit cooldowns reported by subscription providers.
        self._provider_cooldowns: Dict[str, Dict[str, Any]] = {}
        self._provider_recent_expired_cooldowns: Dict[str, Dict[str, Any]] = {}
        self._provider_resume_pending: Dict[tuple[str, str, str], Dict[str, Any]] = {}
        self._oauth_cooldown_notified: set[str] = set()
        self._oauth_cooldown_fallback_roles: set[str] = set()
        self._oauth_error_notified: set[str] = set()
        self._retryable_provider_backoff_state: Dict[str, int] = {}
        # Bumped when a user's Start/Stop/Clear forgets every provider failure.
        self._provider_failure_reset_generation = 0

        # Top-level workflow owners may suppress proof-only Assistant memory for
        # a run without changing the user's persisted Session History setting.
        self._assistant_memory_suppression_owners: set[str] = set()
        # Retrieved Assistant excerpts by pack, reused while that pack is current.
        self._assistant_retrieval_cache: "OrderedDict[tuple[str, str], tuple[int, str]]" = OrderedDict()
        self._assistant_retrieval_lock = asyncio.Lock()
        self._assistant_retrieval_failures: "OrderedDict[tuple[str, str], float]" = OrderedDict()

        # User-visible source of calls made by run-scoped roles (manual proof
        # checks), so their provider activity can be routed to the owning feed.
        self._role_activity_sources: Dict[str, Dict[str, str]] = {}
        # Run-scoped roles whose calls must see only their own source context
        # (a proof check over one session's proofs), so no Assistant memory.
        self._assistant_memory_excluded_roles: set[str] = set()

        # Lower effort an Auto role keeps after a reply ran out of output while
        # thinking, by (role, "role" | "boost"); each entry names its route.
        self._auto_effort_ceilings: "OrderedDict[tuple[str, str], Dict[str, str]]" = OrderedDict()

        # In-flight comparisons of MOTO's token estimate with a provider's own count.
        self._token_measurement_tasks: set[asyncio.Task] = set()

        # Lock for thread-safe state updates
        self._state_lock = asyncio.Lock()

    async def _resolve_call_temperature(
        self,
        *,
        provider: str,
        model: str,
        role_temperature: Optional[float],
        variant: int,
        openrouter_api_key: Optional[str] = None,
    ) -> Optional[float]:
        """Return the temperature one call sends; None sends none (the model's default).

        Variant 0 is the role's own setting. A spread variant starts from the role's
        setting, else the model's published default, else 1.0. Routes that never
        take a temperature get None. ``openrouter_api_key`` is the key this call
        uses (Boost's), for loading OpenRouter metadata when no global key exists.
        """
        if temperature_unsupported_reason(provider, model):
            return None
        if variant <= 0 and role_temperature is None:
            return None
        anchor = role_temperature
        if provider == "openrouter":
            # A set temperature or a spread copy needs to know whether the model
            # takes a temperature at all, and its published default.
            client = await self._sampling_metadata_load_client(openrouter_api_key)
            if client is not None:
                try:
                    await client.ensure_sampling_metadata()
                except Exception as error:  # metadata only picks the starting point
                    logger.debug("OpenRouter sampling metadata unavailable: %s", type(error).__name__)
            accepts, published = openrouter_sampling_metadata(model)
            if accepts is False:
                return None
            if anchor is None:
                anchor = published
        if variant <= 0:
            return role_temperature
        if anchor is None:
            anchor = UNIVERSAL_TEMPERATURE_ANCHOR
        return spread_temperature(anchor, variant)
    
    async def _sampling_metadata_load_client(
        self, call_api_key: Optional[str]
    ) -> Optional[OpenRouterClient]:
        """Return a long-lived client for the shared OpenRouter metadata load.

        The load is shared and outlives a cancelled caller, so it never runs on a
        temporary Boost client that is closed right after its call. With no global
        key, a long-lived metadata-only client is kept for the call's own key.
        """
        client = self._openrouter_client
        if client is None:
            from backend.shared.config import rag_config
            if rag_config.openrouter_api_key:
                self.set_openrouter_api_key(rag_config.openrouter_api_key)
                client = self._openrouter_client
        if client is not None or not call_api_key:
            return client
        current = self._sampling_metadata_client
        if current is not None and (current.api_key == call_api_key or sampling_metadata_load_in_flight()):
            return current
        self._sampling_metadata_client = OpenRouterClient(call_api_key)
        if current is not None:
            await current.close()
        return self._sampling_metadata_client

    def set_broadcast_callback(self, callback: Callable) -> None:
        """Set callback for broadcasting WebSocket events."""
        self._broadcast_callback = callback
    
    async def _broadcast(self, event: str, data: Dict[str, Any] = None) -> None:
        """Broadcast an event through WebSocket."""
        if self._broadcast_callback:
            await self._broadcast_callback(event, data or {})

    async def _broadcast_provider_retry_cooldown(
        self,
        payload: Dict[str, Any],
        *,
        role_id: str = "",
    ) -> None:
        """Publish one additive, secret-safe activity item before a provider retry wait."""
        wait_seconds = max(0.0, float(payload.get("retry_after_seconds") or 0))
        provider_label = str(payload.get("provider_label") or payload.get("provider") or "Provider")
        retry_attempt = max(1, int(payload.get("retry_attempt") or 1))
        reason = str(payload.get("reason") or "transient_provider_error")
        error_summary = sanitize_provider_error_text(
            str(payload.get("error_summary") or ""),
            max_chars=1000,
        ).strip()
        supplied_message = sanitize_provider_error_text(
            str(payload.get("message") or ""),
            max_chars=1800,
        )
        error_label = (
            "connection error"
            if reason in {"connection_error", "stream_error"}
            else "server-side error"
            if reason in {
                "http_error",
                "invalid_response",
                "transient_http_error",
                "upstream_provider_error",
            }
            else "API error"
        )
        retry_message = (
            f"{provider_label} API call will retry after a {wait_seconds:g}-second cooldown "
            f"(retry {retry_attempt})."
        )
        display_role = str(payload.get("role_id") or role_id or "")
        supplied_mode = str(payload.get("workflow_mode") or "").strip().lower()
        workflow_mode = (
            supplied_mode
            if supplied_mode in VALID_WORKFLOW_MODES
            else _retry_workflow_mode(display_role)
        )
        event_payload = canonical_recovery_event("provider_retry_cooldown", {
            "workflow_mode": workflow_mode,
            "provider": str(payload.get("provider") or "unknown"),
            "provider_label": provider_label,
            "role_id": display_role,
            "model": str(payload.get("model") or ""),
            "retry_attempt": retry_attempt,
            "max_attempts": payload.get("max_attempts"),
            "retry_after_seconds": wait_seconds,
            "reason": reason,
            "error_summary": error_summary,
            "correlation_id": str(
                payload.get("correlation_id")
                or payload.get("activity_correlation_id")
                or ""
            ),
            "message": supplied_message or (
                f"{provider_label} {error_label}: {error_summary.rstrip('.')}."
                f" {retry_message}"
                if error_summary
                else retry_message
            ),
        }, recovery_action="retry", retry_layer=str(payload.get("retry_layer") or "adapter"))
        # Route identity joins the event after its correlation and event IDs are
        # fixed, and prefixes only the display message.
        if str(payload.get("route_identity") or "").strip():
            fields = {
                key: payload[key]
                for key in ROUTE_IDENTITY_FIELD_NAMES
                if payload.get(key) is not None
                and (payload[key] != "" or key == "configured_host_provider")
            }
        else:
            raw = {key: payload.get(key) for key in _ROUTE_IDENTITY_INPUT_KEYS}
            raw["provider"] = str(payload.get("provider") or "unknown")
            raw["provider_label_text"] = payload.get("provider_label")
            fields = self._resolve_route_identity(
                display_role,
                raw,
                workflow_mode=workflow_mode,
                model_role_id=str(payload.get("model_role_id") or ""),
            )
        event_payload = _merge_route_fields(event_payload, fields)
        event_payload["message"] = with_route_identity(event_payload["message"], fields)
        source_fields = {
            key: payload[key]
            for key in ("source_type", "source_id", "proof_run_id")
            if payload.get(key)
        } or self._role_activity_source_fields(
            str(payload.get("model_role_id") or ""),
            display_role,
        )
        for key, value in source_fields.items():
            event_payload.setdefault(key, value)
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "provider_retry_cooldown",
            event_payload,
        )
        await self._broadcast("provider_retry_cooldown", stored_payload)

    def _resolve_route_identity(
        self,
        role_id: str,
        raw: Dict[str, Any],
        *,
        workflow_mode: str = "",
        model_role_id: str = "",
        error: Optional[BaseException] = None,
    ) -> Dict[str, str]:
        """Compose route identity from producer keys, a typed error and role settings.

        Producer keys win over the error, and both win over role settings. Role
        settings only describe primary routes of model providers, so non-model
        workflow-loop or storage retries never gain a fabricated model or host.
        """
        display_role = str(role_id or "").strip()
        model_role = str(model_role_id or "").strip()
        identity: Dict[str, Any] = {}
        for key in _ROUTE_IDENTITY_INPUT_KEYS:
            value = raw.get(key)
            if key == "configured_host_provider":
                if value is not None:
                    identity[key] = str(value)
            elif value not in (None, "") and not (
                key == "provider" and is_placeholder_provider(value)
            ):
                identity[key] = value
        provider_hint = str(raw.get("provider") or "").strip()
        if error is not None:
            from_error = route_identity_from_error(error)
            error_role = str(from_error.pop("role_id", "") or "")
            error_label = from_error.pop("provider_label_text", "")
            if "provider" not in identity and from_error.get("provider"):
                # The producer's label described its placeholder provider.
                identity.pop("provider_label_text", None)
            for key, value in from_error.items():
                identity.setdefault(key, value)
            if (
                error_label
                and "provider_label_text" not in identity
                and identity.get("provider") == from_error.get("provider")
            ):
                identity["provider_label_text"] = error_label
            if error_role and not display_role:
                display_role = error_role
            elif error_role and error_role != display_role and not model_role:
                model_role = error_role

        config_role = model_role or display_role
        config = self._role_model_configs.get(config_role) if config_role else None
        provider = str(identity.get("provider") or "").strip().lower()
        route_kind = str(identity.get("route_kind") or "").strip().lower()
        if (
            config is not None
            and route_kind in ("", "primary")
            and (is_model_provider(provider) or not (provider or provider_hint))
        ):
            configured_provider = str(config.provider or "")
            identity.setdefault("configured_provider", configured_provider)
            configured_model = _configured_role_model(config)
            if configured_model:
                identity.setdefault("configured_model", configured_model)
            if not provider and is_model_provider(configured_provider):
                fallback_state = self._role_fallback_state.get(config_role, configured_provider)
                if (
                    fallback_state == "lm_studio"
                    and configured_provider != "lm_studio"
                    and config.lm_studio_fallback_id
                ):
                    provider, _label, _model, fallback_kind = _local_fallback_route(
                        config.lm_studio_fallback_id
                    )
                    identity.setdefault("route_kind", fallback_kind)
                else:
                    provider = configured_provider
                identity["provider"] = provider
                identity.pop("provider_label_text", None)
            if "model" not in identity:
                route_model = _role_route_model(config, provider)
                if route_model:
                    identity["model"] = route_model
            if (
                "configured_host_provider" not in identity
                and provider == "openrouter"
                and configured_provider == "openrouter"
            ):
                identity["configured_host_provider"] = str(config.openrouter_provider or "")

        mode = str(workflow_mode or "").strip().lower()
        if mode not in VALID_WORKFLOW_MODES:
            mode = _retry_workflow_mode(display_role)
        return route_identity_fields(
            workflow_mode=mode,
            role_id=display_role,
            model_role_id=model_role,
            **identity,
        )

    def route_identity_for_role(
        self,
        role_id: str,
        *,
        workflow_mode: str = "",
        error: Optional[BaseException] = None,
        model: str = "",
        provider: str = "",
        route_kind: str = "",
        task_id: str = "",
        model_role_id: str = "",
        configured_host_provider: Optional[str] = None,
    ) -> Dict[str, str]:
        """Return Live Activity route identity fields for one role's provider error.

        Explicit arguments win over identity carried by ``error``, which wins over
        the role's configured route. Unknown or pseudo roles get no settings
        backfill, and a non-model provider such as ``unknown`` or ``chromadb``
        keeps the result to workflow mode and role only.
        """
        return self._resolve_route_identity(
            role_id,
            {
                "model": model,
                "provider": provider,
                "route_kind": route_kind,
                "task_id": task_id,
                "configured_host_provider": configured_host_provider,
            },
            workflow_mode=workflow_mode,
            model_role_id=model_role_id,
            error=error,
        )

    def _provider_retry_callback(
        self,
        role_id: str,
        *,
        route_kind: str = "primary",
        task_id: str = "",
        configured_model: str = "",
        configured_provider: str = "",
        configured_host_provider: Optional[str] = None,
    ) -> Callable[[Dict[str, Any]], Awaitable[None]]:
        correlation_id = f"provider-retry:{uuid.uuid4().hex}"
        route_context = {
            "route_kind": route_kind,
            "task_id": task_id,
            "configured_model": configured_model,
            "configured_provider": configured_provider,
            "configured_host_provider": configured_host_provider,
        }

        async def callback(payload: Dict[str, Any]) -> None:
            retry_task = asyncio.current_task()
            await self.emit_and_wait_for_retry(
                {
                    **_merge_route_fields(payload, route_context),
                    "correlation_id": (
                        payload.get("correlation_id")
                        or payload.get("activity_correlation_id")
                        or correlation_id
                    ),
                },
                role_id=role_id,
                should_stop=lambda: bool(
                    retry_task is not None
                    and retry_task.cancelling()
                ),
            )

        return callback

    async def emit_and_wait_for_retry(
        self,
        payload: Dict[str, Any],
        *,
        role_id: str = "",
        should_stop: Optional[Callable[[], bool]] = None,
        error: Optional[BaseException] = None,
    ) -> bool:
        """Atomically publish a retry wait and perform its stop-aware delay.

        ``error`` optionally supplies typed route identity for the activity item;
        it only fills keys the producer did not provide.
        """
        wait_seconds = max(0.0, float(payload.get("retry_after_seconds") or 0))
        event_payload = dict(payload)
        if error is not None:
            from_error = route_identity_from_error(error)
            error_role = str(from_error.pop("role_id", "") or "")
            error_label = from_error.pop("provider_label_text", "")
            if error_label:
                from_error["provider_label"] = error_label
            event_payload = _merge_route_fields(event_payload, from_error)
            display_role = str(event_payload.get("role_id") or role_id or "")
            if error_role and not display_role:
                event_payload["role_id"] = error_role
            elif error_role and error_role != display_role and not event_payload.get("model_role_id"):
                event_payload["model_role_id"] = error_role
        if not (
            event_payload.get("correlation_id")
            or event_payload.get("activity_correlation_id")
        ):
            event_payload["correlation_id"] = f"provider-retry:{uuid.uuid4().hex}"
        await self._broadcast_provider_retry_cooldown(event_payload, role_id=role_id)
        return await self._sleep_with_optional_stop(
            wait_seconds,
            should_stop,
        )

    async def _broadcast_unrecoverable_codex_error(
        self,
        *,
        role_id: str,
        model: str,
        error: Exception,
        task_id: str = "",
    ) -> None:
        """Notify the UI when a Codex role cannot recover through fallback."""
        notification_key = f"openai_codex_oauth:{role_id}:unrecoverable_codex_error:{model}"
        if notification_key in self._oauth_error_notified:
            return
        self._oauth_error_notified.add(notification_key)
        payload = {
            "role_id": role_id,
            "model": model,
            "provider": "openai_codex_oauth",
            "provider_label": "OpenAI Codex",
            "reason": "unrecoverable_codex_error",
            "recoverable": False,
            "workflow_mode": _retry_workflow_mode(role_id),
            "message": (
                "OpenAI Codex failed and no local fallback is configured. "
                "Please check your OpenAI Codex OAuth connection in OpenRouter/OAuth, "
                "sign in again, and retry."
            ),
            "error_summary": redact_log_text(str(error), 700),
            "oauth_error_message": provider_live_activity_error_message(error),
        }
        payload = _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=payload["workflow_mode"],
            error=error,
            model=model,
            provider="openai_codex_oauth",
            route_kind="primary",
            task_id=task_id,
        ))
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "openai_codex_oauth_error",
            payload,
        )
        await self._broadcast("openai_codex_oauth_error", stored_payload)

    async def _broadcast_unrecoverable_subscription_error(
        self,
        *,
        provider: str,
        role_id: str,
        model: str,
        error: Exception,
        task_id: str = "",
    ) -> None:
        """Notify the UI when an API-key subscription role cannot recover through fallback."""
        client = get_api_key_subscription_client(provider)
        if client is None:
            return
        label = client.provider_label
        reason = f"unrecoverable_{provider}_error"
        notification_key = f"{provider}:{role_id}:{reason}:{model}"
        if notification_key in self._oauth_error_notified:
            return
        self._oauth_error_notified.add(notification_key)
        # Typed guidance names the real fix (plan, model, or a MOTO setting); only an
        # untyped failure falls back to the generic credential hint.
        terminal_guidance = redact_log_text(str(getattr(error, "terminal_guidance", "") or ""), 1800)
        payload = {
            "role_id": role_id,
            "model": model,
            "provider": provider,
            "provider_label": label,
            "reason": reason,
            "recoverable": False,
            "workflow_mode": _retry_workflow_mode(role_id),
            "message": (
                f"{label} could not serve this request. {terminal_guidance}"
                if terminal_guidance
                else (
                    f"{label} failed and no local fallback is configured. "
                    + (
                        client.settings.repair_hint
                        or f"Please check your {label} API key in OpenRouter/OAuth and retry."
                    )
                )
            ),
            "error_summary": redact_log_text(str(error), 700),
            "oauth_error_message": provider_live_activity_error_message(error),
        }
        if terminal_guidance:
            payload["terminal_guidance"] = terminal_guidance
        payload = _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=payload["workflow_mode"],
            error=error,
            model=model,
            provider=provider,
            route_kind="primary",
            task_id=task_id,
        ))
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "subscription_provider_error",
            payload,
        )
        await self._broadcast("subscription_provider_error", stored_payload)

    async def _broadcast_unrecoverable_xai_grok_error(
        self,
        *,
        role_id: str,
        model: str,
        error: Exception,
        task_id: str = "",
    ) -> None:
        """Notify the UI when a Grok OAuth role cannot recover through fallback."""
        reason = (
            error.reason
            if isinstance(error, ProviderRepairRequiredError)
            else "unrecoverable_xai_grok_error"
        )
        # The dedupe key keeps its original owner-mode composition so already
        # notified alerts are not replayed; the payload names the role's workflow.
        notification_key = (
            f"xai_grok_oauth:{_active_notification_workflow_mode() or 'unknown'}:"
            f"{role_id}:{reason}:{model}"
        )
        if notification_key in self._oauth_error_notified:
            return
        self._oauth_error_notified.add(notification_key)
        workflow_mode = _retry_workflow_mode(role_id)
        payload = {
            "role_id": role_id,
            "model": model,
            "provider": "xai_grok_oauth",
            "provider_label": "xAI Grok",
            "reason": reason,
            "recoverable": False,
            "workflow_mode": workflow_mode,
            "message": (
                error.safe_message
                if isinstance(error, ProviderRepairRequiredError)
                else (
                    "xAI Grok failed and no local fallback is configured. "
                    "Please check your xAI Grok OAuth connection in OpenRouter/OAuth, "
                    "sign in again, and retry. If xAI reports subscription or credit limits, "
                    "check your SuperGrok/X Premium entitlement."
                )
            ),
            "error_summary": redact_log_text(str(error), 700),
            "oauth_error_message": provider_live_activity_error_message(error),
            "terminal_guidance": (
                error.terminal_guidance
                if isinstance(error, ProviderRepairRequiredError)
                else ""
            ),
        }
        # A repair error contributes its configured route, host and task fields.
        payload = _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=workflow_mode,
            error=error,
            model=model,
            provider="xai_grok_oauth",
            route_kind="primary",
            task_id=task_id,
        ))
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "oauth_provider_error",
            payload,
        )
        await self._broadcast("oauth_provider_error", stored_payload)

    @staticmethod
    def _cooldown_until_from_error(error: Any) -> int:
        if error.resets_at:
            return int(error.resets_at)
        if error.resets_in_seconds:
            return int(time.time()) + int(error.resets_in_seconds)
        raise ValueError("Timed provider cooldown requires a credible reset time")

    def get_provider_cooldown(self, provider: str) -> Optional[Dict[str, Any]]:
        """Return active cooldown metadata for a provider, clearing expired entries."""
        provider_key = str(provider or "").strip()
        if not provider_key:
            return None
        cooldown = self._provider_cooldowns.get(provider_key)
        if not cooldown:
            return None
        cooldown_until = int(cooldown.get("cooldown_until") or cooldown.get("resets_at") or 0)
        if cooldown_until and cooldown_until <= int(time.time()):
            self._provider_cooldowns.pop(provider_key, None)
            self._provider_recent_expired_cooldowns[provider_key] = dict(cooldown)
            self._oauth_cooldown_notified = {
                key for key in self._oauth_cooldown_notified if not key.startswith(f"{provider_key}:")
            }
            return None
        resets_in_seconds = max(1, cooldown_until - int(time.time())) if cooldown_until else None
        return {**cooldown, "resets_in_seconds": resets_in_seconds}

    def is_provider_cooling_down(self, provider: str) -> bool:
        return self.get_provider_cooldown(provider) is not None

    @staticmethod
    def _retryable_provider_key(
        provider: str,
        role_id: str,
        model: str,
        reason: str = "",
    ) -> str:
        return "|".join(
            part.strip().lower()
            for part in (provider or "unknown", role_id or "unknown", model or "unknown", reason or "retryable")
        )

    @staticmethod
    async def _sleep_with_optional_stop(
        seconds: float,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Compatibility seam over the canonical stop-aware recovery wait."""
        return await provider_recovery_runtime.sleep_stop_aware(seconds, should_stop)

    def _clear_retryable_provider_backoff(self, provider: str, role_id: str, model: str) -> None:
        prefix = self._retryable_provider_key(provider, role_id, model).rsplit("|", 1)[0] + "|"
        self._retryable_provider_backoff_state = {
            key: value
            for key, value in self._retryable_provider_backoff_state.items()
            if not key.startswith(prefix)
        }

    @staticmethod
    def _as_retryable_provider_error(
        *,
        provider: str,
        provider_label: str,
        role_id: str,
        model: str,
        error: Exception,
        route_kind: str = "",
        task_id: str = "",
        configured_provider: str = "",
        configured_model: str = "",
        configured_host_provider: Optional[str] = None,
    ) -> RetryableProviderError:
        error_summary = sanitize_provider_error_text(
            getattr(error, "safe_message", "") or str(error),
            max_chars=1000,
        )
        message = (
            f"{provider_label} transient provider failure for role '{role_id}' "
            f"after internal retries: {error_summary}"
        )
        # Only the host-side facts the adapter observed come from the typed error.
        route_identity = route_identity_from_error(error)
        if configured_host_provider is None:
            configured_host_provider = route_identity.get("configured_host_provider")
        return RetryableProviderError(
            provider=provider,
            provider_label=provider_label,
            role_id=role_id,
            model=model,
            reason="transient_provider_error",
            message=message,
            error_summary=error_summary,
            route_kind=route_kind,
            task_id=task_id,
            configured_provider=configured_provider,
            configured_model=configured_model,
            configured_host_provider=configured_host_provider,
            upstream_host_provider=str(route_identity.get("upstream_host_provider") or ""),
            auto_fallback_from_host=str(route_identity.get("auto_fallback_from_host") or ""),
            provider_request_id=str(route_identity.get("provider_request_id") or ""),
        )

    @staticmethod
    def _as_provider_repair_error(
        *,
        provider: str,
        provider_label: str,
        role_id: str,
        model: str,
        error: Exception,
        reason: str = "provider_repair_required",
        terminal_guidance: str = "",
    ) -> ProviderRepairRequiredError:
        """Normalize a definitive route failure without replaying provider payloads."""
        if isinstance(error, ProviderRepairRequiredError):
            return error
        route = getattr(error, "route", None)
        error_detail = getattr(error, "safe_message", "") or str(error)
        # The provider's own reason (billing, revoked key, model access) is what
        # the operator must repair, so it travels in the message every log shows.
        reason_text = sanitize_provider_error_text(error_detail, max_chars=600)
        return ProviderRepairRequiredError(
            provider=provider,
            provider_label=provider_label,
            role_id=role_id,
            model=model,
            reason=reason,
            message=(
                f"{provider_label} could not serve role '{role_id}'. "
                "The configured provider route requires operator repair."
                + (f" Provider reported: {reason_text}" if reason_text else "")
            ),
            terminal_guidance=terminal_guidance or (
                f"Repair the {provider_label} credential, entitlement, model selection, "
                "or local service, then retry the workflow."
            ),
            configured_provider=getattr(route, "configured_provider", "") or provider,
            configured_model=getattr(route, "configured_model", "") or model,
            effective_host_provider=(
                getattr(route, "upstream_host_provider", "")
                or getattr(route, "host_provider", "")
            ),
            route_kind=getattr(route, "route_kind", ""),
            error_detail=error_detail,
            configured_host_provider=(
                (getattr(route, "host_provider", "") or "")
                if route is not None
                else None
            ),
            upstream_host_provider=getattr(route, "upstream_host_provider", "") or "",
            auto_fallback_from_host=getattr(route, "auto_fallback_from_host", "") or "",
            task_id=getattr(route, "task_id", "") or "",
        )

    @staticmethod
    def is_provider_failure(error: Exception) -> bool:
        """Return whether an exception belongs to provider recovery, not validation."""
        return isinstance(
            error,
            (
                RetryableProviderError,
                ProviderRepairRequiredError,
                ProviderContextLengthError,
                ProviderRouteError,
                CreditExhaustionError,
                FreeModelExhaustedError,
                OpenRouterPrivacyPolicyError,
            ),
        ) or is_transient_model_call_error(error)

    async def wait_for_retryable_provider_error(
        self,
        error: RetryableProviderError,
        *,
        role_id: str = "",
        should_stop: Optional[Callable[[], bool]] = None,
        activity_callback: Optional[
            Callable[[str, Dict[str, Any]], Awaitable[None]]
        ] = None,
        workflow_mode: str = "",
    ) -> None:
        """Apply one standard workflow-level backoff for retryable provider failures.

        ``workflow_mode`` names the owning workflow when the caller knows it
        (for example a manual proof check started while another workflow owns
        the session); otherwise it is derived from the active owner and role.
        """
        if isinstance(error, ProviderCooldownError):
            await self.wait_for_provider_cooldown(
                error,
                role_id=role_id,
                should_stop=should_stop,
                workflow_mode=workflow_mode,
            )
            return

        provider = str(error.provider or "").strip() or "unknown"
        active_role = error.role_id or role_id or "unknown"
        display_role = role_id or active_role
        model = str(error.model or "").strip()
        key = self._retryable_provider_key(provider, active_role, model, error.reason)
        failure_count = self._retryable_provider_backoff_state.get(key, 0) + 1
        self._retryable_provider_backoff_state[key] = failure_count
        wait_seconds = int(error.retry_after_seconds or min(60 * (2 ** (failure_count - 1)), 900))
        safe_error_detail = sanitize_provider_error_text(
            error.error_summary or provider_live_activity_error_message(error),
            max_chars=OAUTH_LIVE_ERROR_MAX_CHARS,
        )
        # Identity is built before the activity callback so callback consumers
        # (such as proof_retry_* events) and the broadcast share one payload.
        fields = self._resolve_route_identity(
            display_role,
            {"provider": provider},
            workflow_mode=workflow_mode,
            model_role_id=(
                error.role_id
                if error.role_id and error.role_id != display_role
                else ""
            ),
            error=error,
        )
        activity_payload = _merge_route_fields({
            "provider": provider,
            "provider_label": error.provider_label or provider,
            "role_id": display_role,
            "model": model,
            "retry_attempt": failure_count,
            "retry_after_seconds": wait_seconds,
            "reason": error.reason,
            "error_summary": safe_error_detail,
            "retry_layer": "workflow",
        }, fields)
        provider_label = activity_payload["provider_label"]
        logger.warning(
            "%s retryable provider failure for role '%s' (model %s, host %s; attempt %s after "
            "provider retries); waiting %s seconds before retry: %s",
            provider_label,
            display_role,
            activity_payload.get("model") or "unknown",
            _route_log_host(fields),
            failure_count,
            wait_seconds,
            error,
        )
        activity_payload["message"] = with_route_identity(
            f"{provider_label} API error: "
            f"{safe_error_detail.rstrip('.')}. "
            f"{provider_label} API call will retry after a "
            f"{wait_seconds:g}-second cooldown (retry {failure_count}).",
            fields,
        )
        if activity_callback is not None:
            await activity_callback("waiting", activity_payload)
        await self.emit_and_wait_for_retry(
            activity_payload,
            role_id=display_role,
            should_stop=should_stop,
        )
        if (
            activity_callback is not None
            and not (should_stop is not None and should_stop())
        ):
            await activity_callback("resuming", activity_payload)

    async def wait_for_provider_cooldown(
        self,
        error: ProviderCooldownError,
        *,
        role_id: str = "",
        should_stop: Optional[Callable[[], bool]] = None,
        workflow_mode: str = "",
    ) -> None:
        """Sleep until a provider usage-limit cooldown expires or stop is requested."""
        provider = str(error.provider or "").strip() or "unknown"
        active_role = role_id or error.role_id or "unknown"
        fields = self._resolve_route_identity(
            active_role,
            {"provider": provider},
            workflow_mode=workflow_mode,
            model_role_id=(
                error.role_id
                if error.role_id and error.role_id != active_role
                else ""
            ),
            error=error,
        )
        waited_for_cooldown = False
        cooldown_chunk_attempt = 0
        reset_generation = self._provider_failure_reset_generation
        while self.is_provider_cooling_down(provider):
            if should_stop is not None and should_stop():
                return
            waited_for_cooldown = True
            cooldown = self.get_provider_cooldown(provider) or {}
            wait_seconds = cooldown.get("resets_in_seconds")
            if wait_seconds is None and error.resets_in_seconds is not None:
                wait_seconds = error.resets_in_seconds
            if wait_seconds is None and error.resets_at:
                wait_seconds = max(1, int(error.resets_at) - int(time.time()))
            wait_seconds = max(1, min(int(wait_seconds or 60), 300))
            cooldown_chunk_attempt += 1
            logger.warning(
                "%s usage-limit cooldown active for role '%s' (model %s, host %s); "
                "waiting %s seconds before retry",
                error.provider_label or provider,
                active_role,
                fields.get("model") or "unknown",
                _route_log_host(fields),
                wait_seconds,
            )
            await self.emit_and_wait_for_retry(
                _merge_route_fields({
                    "provider": provider,
                    "provider_label": error.provider_label or provider,
                    "role_id": active_role,
                    "model": error.model,
                    "retry_attempt": cooldown_chunk_attempt,
                    "retry_after_seconds": wait_seconds,
                    "reason": "usage_limit_cooldown",
                    "cooldown_until": (
                        cooldown.get("cooldown_until")
                        or cooldown.get("resets_at")
                        or error.resets_at
                    ),
                }, fields),
                role_id=active_role,
                # A cleared cooldown (a user's Start/Stop/Clear) ends the wait at once.
                should_stop=lambda: bool(
                    (should_stop is not None and should_stop())
                    or provider not in self._provider_cooldowns
                ),
            )
            if should_stop is not None and should_stop():
                return
        if (
            waited_for_cooldown
            and not (should_stop is not None and should_stop())
            # A user's reset ended the wait: the limit never expired, so no "resumed" event.
            and reset_generation == self._provider_failure_reset_generation
        ):
            expired = self._provider_recent_expired_cooldowns.get(provider, {})
            self._provider_resume_pending[(provider, active_role, str(error.model or ""))] = {
                **expired,
                "provider": provider,
                "provider_label": error.provider_label or expired.get("provider_label") or provider,
                "role_id": active_role,
                "model": error.model,
                "resets_at": error.resets_at or expired.get("resets_at"),
                "cooldown_until": error.resets_at or expired.get("cooldown_until"),
                # The waiting role's workflow, not the role that first hit the limit.
                "workflow_mode": str(fields.get("workflow_mode") or ""),
            }

    async def _confirm_provider_usage_limit_resumed(
        self,
        *,
        provider: str,
        provider_label: str,
        role_id: str,
        model: str,
        task_id: str = "",
    ) -> None:
        """Emit one durable resume event only after a real provider success."""
        key = (provider, role_id, model)
        pending = self._provider_resume_pending.pop(key, None)
        if pending is None:
            return
        self._provider_recent_expired_cooldowns.pop(provider, None)
        self._provider_resume_pending = {
            pending_key: pending_value
            for pending_key, pending_value in self._provider_resume_pending.items()
            if pending_key[0] != provider
        }
        reset_at = int(pending.get("cooldown_until") or pending.get("resets_at") or 0)
        safe_model = str(model or "*").replace(":", "_")
        payload = canonical_recovery_event("provider_cooldown_resumed", {
            "notification_key": (
                f"{provider}:{role_id}:usage_limit_resumed:"
                f"{safe_model}@{reset_at or 'elapsed'}"
            ),
            "provider": provider,
            "provider_label": provider_label,
            "role_id": role_id,
            "model": model,
            "reason": "usage_limit_resumed",
            "recoverable": True,
            "workflow_mode": pending.get("workflow_mode") or _retry_workflow_mode(role_id),
            "resets_at": reset_at or None,
            "cooldown_until": reset_at or None,
            "message": (
                f"{provider_label} responded successfully for {role_id}; "
                "automatic provider work resumed."
            ),
        }, recovery_action="recovery_confirmed")
        payload = _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=str(payload.get("workflow_mode") or ""),
            model=model,
            provider=provider,
            route_kind="primary",
            task_id=task_id,
        ))
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "provider_usage_limit_resumed",
            payload,
        )
        await self._broadcast("provider_usage_limit_resumed", stored_payload)

    async def wait_for_oauth_provider_cooldown(
        self,
        error: ProviderCooldownError,
        *,
        role_id: str = "",
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Compatibility wrapper for the original OAuth-specific helper."""
        await self.wait_for_provider_cooldown(error, role_id=role_id, should_stop=should_stop)

    def _mark_provider_cooldown(
        self,
        error: Any,
        *,
        role_id: str,
        model: str,
        task_id: str = "",
    ) -> Dict[str, Any]:
        cooldown_until = self._cooldown_until_from_error(error)
        resets_in_seconds = max(1, cooldown_until - int(time.time()))
        provider = str(getattr(error, "provider", "") or "unknown")
        provider_label = str(getattr(error, "provider_label", "") or provider)
        payload = canonical_recovery_event("provider_cooldown_started", {
            "provider": provider,
            "provider_label": provider_label,
            "role_id": role_id,
            "model": model,
            "reason": "usage_limit_reached",
            "recoverable": True,
            "workflow_mode": _retry_workflow_mode(role_id),
            "plan_type": str(getattr(error, "plan_type", "") or ""),
            "resets_at": cooldown_until,
            "cooldown_until": cooldown_until,
            "resets_in_seconds": resets_in_seconds,
            "message": (
                f"{provider_label} usage limit reached for {role_id}. "
                f"Provider reports reset in {resets_in_seconds} seconds."
            ),
            "error_summary": redact_log_text(str(error), 700),
            "oauth_error_message": provider_live_activity_error_message(error),
        }, recovery_action="cooldown")
        payload = _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=str(payload.get("workflow_mode") or ""),
            error=error,
            model=model,
            provider=provider,
            route_kind="primary",
            task_id=task_id,
        ))
        self._provider_cooldowns[provider] = payload
        return payload

    def _mark_oauth_provider_cooldown(
        self,
        error: Any,
        *,
        role_id: str,
        model: str,
        task_id: str = "",
    ) -> Dict[str, Any]:
        """Compatibility wrapper for the original OAuth-specific helper."""
        return self._mark_provider_cooldown(error, role_id=role_id, model=model, task_id=task_id)

    def _cooldown_payload_for_role(
        self,
        cooldown: Dict[str, Any],
        *,
        role_id: str,
        model: str,
        task_id: str = "",
    ) -> Dict[str, Any]:
        """Reuse a provider-wide cooldown payload for another role's blocked call.

        The cooldown is shared across roles, so the event identity, workflow mode
        and route identity derived for the role that first hit the limit are
        rebuilt for this role; its notification then never replaces that role's.
        """
        payload = {
            key: value
            for key, value in cooldown.items()
            if key not in _ROLE_SCOPED_ROUTE_IDENTITY_KEYS
            and key not in _COOLDOWN_EVENT_IDENTITY_KEYS
        }
        payload.update({
            "role_id": role_id,
            "model": model,
            "workflow_mode": _retry_workflow_mode(role_id),
        })
        payload = canonical_recovery_event(
            "provider_cooldown_started",
            payload,
            recovery_action="cooldown",
        )
        return _merge_route_fields(payload, self.route_identity_for_role(
            role_id,
            workflow_mode=str(payload.get("workflow_mode") or ""),
            model=model,
            provider=str(payload.get("provider") or ""),
            route_kind="primary",
            task_id=task_id,
        ))

    async def _broadcast_provider_usage_limit(
        self,
        payload: Dict[str, Any],
        *,
        fallback_model: str = "",
    ) -> None:
        notify_payload = dict(payload)
        provider_label = notify_payload.get("provider_label", "OAuth provider")
        role_id = notify_payload.get("role_id", "a role")
        resets_in_seconds = notify_payload.get("resets_in_seconds")
        if fallback_model:
            fallback_provider, fallback_label, fallback_model, _kind = _local_fallback_route(fallback_model)
            notify_payload["fallback_model"] = fallback_model
            notify_payload["fallback_provider"] = fallback_provider
            notify_payload["message"] = (
                f"{provider_label} usage limit reached for "
                f"{role_id}. Using {fallback_label} fallback model {fallback_model} "
                f"until the provider reset."
            )
        elif notify_payload.get("reason") == "usage_limit_reached":
            reset_text = (
                f" Provider reports reset in {resets_in_seconds} seconds."
                if resets_in_seconds is not None
                else ""
            )
            notify_payload["message"] = (
                f"{provider_label} usage limit reached for {role_id}."
                " Roles without fallback will wait until the provider reset."
                f"{reset_text}"
            )
        cooldown_key = (
            f"{notify_payload.get('provider')}:{notify_payload.get('role_id')}:"
            f"{notify_payload.get('model')}:{notify_payload.get('cooldown_until')}:"
            f"{notify_payload.get('fallback_model', '')}"
        )
        if cooldown_key in self._oauth_cooldown_notified:
            return
        self._oauth_cooldown_notified.add(cooldown_key)
        stored_payload = await asyncio.to_thread(
            record_provider_notification,
            "oauth_provider_usage_limited",
            notify_payload,
        )
        await self._broadcast("oauth_provider_usage_limited", stored_payload)

    async def _broadcast_oauth_usage_limit(
        self,
        payload: Dict[str, Any],
        *,
        fallback_model: str = "",
    ) -> None:
        """Compatibility wrapper for the original OAuth-specific helper."""
        await self._broadcast_provider_usage_limit(payload, fallback_model=fallback_model)
    
    async def _with_hung_connection_watchdog(
        self,
        coro,
        role_id: str,
        model: str,
        provider: str,
        timeout_seconds: int = 1500,
        *,
        provider_id: str = "",
        route_kind: str = "",
        task_id: str = "",
        configured_host_provider: Optional[str] = None,
    ):
        """Wrap an API call with a non-canceling watchdog (default every 25 minutes).

        The alert repeats every ``timeout_seconds`` for as long as the call is
        still running; the call itself is never cancelled or timed out. A
        non-positive interval alerts once, since repeating it would spin.
        ``provider`` is the display text the alert has always carried;
        ``provider_id`` and the route keywords only supply route identity.
        """
        call_token = uuid.uuid4().hex[:12]

        async def _watchdog():
            loop = asyncio.get_running_loop()
            started = loop.time()
            alert_index = 0
            while True:
                alert_index += 1
                elapsed_seconds = timeout_seconds * alert_index
                await asyncio.sleep(max(0.0, started + elapsed_seconds - loop.time()))
                minutes = max(0, elapsed_seconds) // 60
                logger.warning(
                    "API call for role '%s' using %s via %s has been running for %s+ minutes - possible hung connection",
                    redact_log_text(role_id, 120),
                    redact_log_text(model, 160),
                    redact_log_text(provider, 120),
                    minutes,
                )
                try:
                    fields = self.route_identity_for_role(
                        role_id,
                        model=model,
                        provider=provider_id,
                        route_kind=route_kind,
                        task_id=task_id,
                        configured_host_provider=configured_host_provider,
                    )
                    # Each repeat carries its own event identity so feeds show it as a new row.
                    await self._broadcast("hung_connection_alert", _merge_route_fields({
                        "role_id": role_id,
                        "model": model,
                        "provider": provider,
                        "provider_label": fields.get("provider_label", ""),
                        "elapsed_minutes": minutes,
                        "alert_index": alert_index,
                        "event_id": f"hung_connection_alert:{call_token}:{alert_index}",
                        "message": (
                            f"This call has been running for {minutes}+ minutes. "
                            "The model may still be thinking; you can keep waiting or lower reasoning effort "
                            "in Settings if this repeats."
                        )
                    }, fields))
                except Exception as exc:
                    # One failed alert must not silence the later repeats for this call.
                    logger.warning(
                        "Hung-connection alert for role '%s' could not be published: %s",
                        redact_log_text(role_id, 120),
                        type(exc).__name__,
                    )
                if timeout_seconds <= 0:
                    return

        watchdog_task = asyncio.create_task(_watchdog())
        try:
            return await coro
        finally:
            watchdog_task.cancel()
            await asyncio.gather(watchdog_task, return_exceptions=True)

    def set_model_tracking_callback(self, callback: Optional[Callable]) -> None:
        """
        Set callback for model usage tracking during Tier 3 final answer generation.
        
        The callback is called after each successful API call with the model ID used.
        Used to track which models contribute to the final answer and tally API calls.
        
        Args:
            callback: Async function that takes model_id (str) as argument, or None to disable
        """
        self._model_tracking_callback = callback
        if callback:
            logger.info("Model tracking callback set for Tier 3")
        else:
            logger.info("Model tracking callback cleared")
    
    @staticmethod
    def _infer_api_log_workflow(task_id: str, role_id: str) -> str:
        """Infer the API-log namespace used by the shared log tab."""
        task = (task_id or "").strip().lower()
        role = (role_id or "").strip().lower()
        if role.startswith("leanoj_") or task.startswith("leanoj_"):
            return "leanoj"
        return "autonomous"

    @staticmethod
    def _prompt_for_logging(messages: Optional[List[Dict[str, Any]]]) -> str:
        """Return a safe prompt preview source without raw tool-result content."""
        if not messages:
            return ""

        message = messages[-1]
        role = str(message.get("role") or "")
        content = message.get("content", "")

        if role == "tool":
            tool_name = str(message.get("name") or "")
            tool_call_id = str(message.get("tool_call_id") or "")
            content_len = len(content) if isinstance(content, str) else len(str(content or ""))
            return (
                "[tool message redacted for API logging; "
                f"name={tool_name or 'unknown'}, "
                f"tool_call_id_present={bool(tool_call_id)}, "
                f"content_length={content_len}]"
            )

        if isinstance(content, str):
            return content
        try:
            return json.dumps(content, ensure_ascii=False)
        except Exception:
            return str(content or "")

    async def _default_api_logger_callback(
        self,
        task_id,
        role_id,
        model,
        provider,
        prompt,
        response,
        tokens_used,
        duration_ms,
        success,
        error,
        phase,
    ) -> None:
        """Persist API calls even when no workflow-specific logger is active."""
        try:
            from backend.autonomous.memory.autonomous_api_logger import autonomous_api_logger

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
                phase=phase or self._current_autonomous_phase,
                workflow=self._infer_api_log_workflow(task_id, role_id),
            )
        except Exception as e:
            logger.error(f"Failed to log API call in default logger: {e}")

    def set_autonomous_logger_callback(self, callback: Optional[Callable]) -> None:
        """
        Set callback for autonomous API logging.
        
        The callback is called after each API call with full details for logging.
        
        Args:
            callback: Async function with signature:
                      callback(task_id, role_id, model, provider, prompt, response, 
                               tokens_used, duration_ms, success, error, phase)
                      or None to restore default all-call logging
        """
        self._autonomous_logger_callback = callback or self._default_api_logger_callback
        if callback:
            logger.info("Autonomous API logger callback set")
        else:
            logger.info("Autonomous API logger callback restored to default")
    
    def set_autonomous_phase(self, phase: str) -> None:
        """
        Set the current autonomous research phase for logging context.
        
        Args:
            phase: Phase identifier ("topic_selection", "brainstorm", "paper_compilation", "tier3")
        """
        self._current_autonomous_phase = phase
    
    async def _track_model_usage(self, model_id: str) -> None:
        """
        Track model usage if tracking callback is set.
        
        Args:
            model_id: The model ID that was used for the API call
        """
        # Background-service calls are never credited as paper/Tier 3 authors.
        if current_background_service():
            return
        if self._model_tracking_callback:
            try:
                await self._model_tracking_callback(model_id)
            except Exception as e:
                logger.error(f"Error in model tracking callback: {e}")

    def _annotate_response_with_call_metadata(
        self,
        response: Dict[str, Any],
        *,
        task_id: str,
        role_id: str,
        configured_model: str,
        actual_model: str,
        configured_provider: Optional[str],
        actual_provider: str,
        boosted: bool,
        boost_mode: Optional[str] = None,
        openrouter_provider: Optional[str] = None,
        openrouter_reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach effective routing details to a successful API response."""
        if not isinstance(response, dict):
            return response

        response[self.CALL_METADATA_KEY] = {
            "task_id": task_id,
            "role_id": role_id,
            "configured_model": configured_model,
            "effective_model": actual_model,
            "configured_provider": configured_provider or actual_provider,
            "effective_provider": actual_provider,
            "provider": actual_provider,
            "boosted": boosted,
            "boost_mode": boost_mode,
            "openrouter_provider": openrouter_provider,
            "openrouter_reasoning_effort": openrouter_reasoning_effort,
        }
        return response

    def _schedule_token_measurement(
        self,
        response: Any,
        messages: List[Dict[str, Any]],
        *,
        role_id: str,
        uses_tools: bool,
    ) -> None:
        """Compare the provider's reported input tokens with MOTO's own count.

        Uses only what the completed call already returned, so it costs no extra
        request. Counting runs in a background thread and never delays the answer.
        Tool conversations are skipped because tool schemas and protocol turns add
        tokens MOTO's prompt budgets do not count.
        """
        try:
            if uses_tools or not isinstance(response, dict):
                return
            provider_tokens = (response.get("usage") or {}).get("prompt_tokens")
            if isinstance(provider_tokens, bool) or not isinstance(provider_tokens, int) or provider_tokens <= 0:
                return
            metadata = response.get(self.CALL_METADATA_KEY) or {}
            effective_key = normalize_model_key(
                metadata.get("effective_provider"), metadata.get("effective_model")
            )
            if effective_key is None:
                return
            texts: List[str] = []
            for message in messages:
                content = message.get("content")
                if not isinstance(content, str) or message.get("tool_calls") or message.get("role") == "tool":
                    return
                texts.append(content)
            role_config = self._role_model_configs.get(role_id)
            role_key = token_calibration.role_model_key(role_id)
            # A role's primary route is measured under its configured model (a
            # provider may resolve a MOTO alias to another id); Boost, fallback, and
            # free-model rotation calls are measured under the model that answered.
            key = effective_key
            if role_config is not None and role_key is not None and not metadata.get("boosted"):
                if role_config.provider == effective_key[0] and (
                    role_config.provider != "openrouter" or role_key == effective_key
                ):
                    key = role_key
            context_window = int(role_config.context_window or 0) if role_config is not None and key == role_key else 0
            if not token_calibration.wants_sample(key, sum(len(text) for text in texts), context_window):
                return
            task = asyncio.create_task(
                self._measure_token_ratio(key, "\n".join(texts), provider_tokens, context_window)
            )
        except Exception as exc:
            logger.debug("Token measurement skipped: %s", redact_log_text(exc, 240))
            return
        self._token_measurement_tasks.add(task)
        task.add_done_callback(self._token_measurement_tasks.discard)

    async def _measure_token_ratio(
        self,
        key: Tuple[str, str],
        text: str,
        provider_tokens: int,
        context_window: int,
    ) -> None:
        try:
            moto_tokens = await asyncio.to_thread(count_tokens, text)
            if token_calibration.record(key, moto_tokens, provider_tokens, context_window):
                await token_calibration.save()
        except Exception as exc:
            logger.debug("Token measurement failed: %s", redact_log_text(exc, 240))

    def extract_call_metadata(self, response: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Return routing metadata attached to a successful API response."""
        if not isinstance(response, dict):
            return {}

        metadata = response.get(self.CALL_METADATA_KEY)
        if isinstance(metadata, dict):
            return metadata.copy()
        return {}

    @staticmethod
    def _response_token_usage(response: Any) -> Dict[str, Optional[int]]:
        usage = response.get("usage") if isinstance(response, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        return {
            name: value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
            for name, value in (
                ("input_tokens", usage.get("prompt_tokens")),
                ("output_tokens", usage.get("completion_tokens")),
            )
        }

    def extract_call_usage(self, response: Optional[Dict[str, Any]]) -> Dict[str, Optional[int]]:
        """Completed model calls and tokens behind one answer.

        A Supercharge answer reports every call its role made for it (validator
        calls are the validator's own). A token count the provider did not
        report is None, never zero.
        """
        combined = self.extract_call_metadata(response).get("answer_usage")
        if isinstance(combined, dict):
            return dict(combined)
        return {"model_calls": 1, **self._response_token_usage(response)}

    @staticmethod
    def _effective_max_tokens(explicit_max_tokens: Optional[int], configured_max_tokens: Optional[int], role_id: str) -> int:
        """Use the configured role budget as the ceiling for every provider call."""
        try:
            configured = int(configured_max_tokens)
        except (TypeError, ValueError):
            configured = 0
        if configured <= 0:
            raise ValueError(f"Role '{role_id}' requires a positive max output token setting.")

        if explicit_max_tokens is None:
            return configured

        try:
            explicit = int(explicit_max_tokens)
        except (TypeError, ValueError):
            explicit = 0
        if explicit <= 0:
            raise ValueError(f"Role '{role_id}' received a non-positive max output token override.")
        return min(explicit, configured)
    
    def set_openrouter_api_key(self, api_key: str) -> None:
        """
        Set OpenRouter API key and initialize client.
        
        Args:
            api_key: OpenRouter API key
        """
        self._openrouter_api_key = api_key
        if api_key:
            self._openrouter_client = OpenRouterClient(api_key)
            logger.info("OpenRouter client initialized")
        else:
            self._openrouter_client = None
            logger.info("OpenRouter client disabled (no API key)")

    def _get_fastembed_provider(self, model_name: Optional[str] = None) -> FastEmbedProvider:
        """Return the hosted in-process embedding provider for generic mode."""
        desired_model = model_name or FASTEMBED_MODEL_NAME
        if self._fastembed_provider is None or self._fastembed_provider.model_name != desired_model:
            self._fastembed_provider = FastEmbedProvider(model_name=desired_model)
        return self._fastembed_provider
    
    def set_role_activity_source(
        self,
        role_ids: List[str],
        *,
        source_type: str = "",
        source_id: str = "",
        proof_run_id: str = "",
    ) -> None:
        """Record which user-visible source a run-scoped role's calls belong to.

        The source travels on that role's provider activity as routing data only;
        it never enters correlation, notification, or backoff keys.
        """
        source = {
            key: redact_log_text(value, limit)
            for key, value, limit in (
                ("source_type", source_type, 40),
                ("source_id", source_id, 240),
                ("proof_run_id", proof_run_id, 120),
            )
            if value
        }
        for role_id in role_ids:
            if role_id and source:
                self._role_activity_sources[role_id] = dict(source)

    def clear_role_activity_source(self, role_ids: List[str]) -> None:
        for role_id in role_ids:
            self._role_activity_sources.pop(role_id, None)

    @staticmethod
    def _registered_role_key(role_id: str, registered_roles) -> Optional[str]:
        """Return the registered role matching a role ID or one of its run-suffixed variants."""
        if not role_id:
            return None
        if role_id in registered_roles:
            return role_id
        for registered_role in registered_roles:
            if role_id.startswith(f"{registered_role}_"):
                return registered_role
        return None

    def _role_activity_source_fields(self, *role_ids: str) -> Dict[str, str]:
        """Return the registered source for a role, including run-suffixed variants."""
        for role_id in role_ids:
            registered_role = self._registered_role_key(role_id, self._role_activity_sources)
            if registered_role is not None:
                return dict(self._role_activity_sources[registered_role])
        return {}

    def set_assistant_memory_excluded_roles(self, role_ids: List[str], excluded: bool) -> None:
        """Keep Assistant memory out of (or let it back into) run-scoped roles' calls."""
        for role_id in role_ids:
            if not role_id:
                continue
            if excluded:
                self._assistant_memory_excluded_roles.add(role_id)
            else:
                self._assistant_memory_excluded_roles.discard(role_id)

    def _assistant_memory_blocked_for_role(self, role_id: str, task_id: str, prompt: str) -> bool:
        """Return True when a call must not receive Assistant memory context."""
        return (
            self._assistant_memory_role_is_excluded(role_id, task_id, prompt)
            or self._registered_role_key(role_id, self._assistant_memory_excluded_roles) is not None
        )

    def configure_role(self, role_id: str, config: ModelConfig) -> None:
        """
        Configure a role with model settings.
        
        Args:
            role_id: Role identifier (e.g., "aggregator_submitter_1", "compiler_validator")
            config: Model configuration (includes provider, model_id, openrouter_model_id, 
                    lm_studio_fallback_id, and optionally openrouter_provider)
        """
        if int(config.context_window or 0) <= 0 or int(config.max_output_tokens or 0) <= 0:
            raise ValueError(
                f"Role '{role_id}' requires explicit positive context_window and max_output_tokens settings."
            )
        if int(config.max_output_tokens) >= int(config.context_window):
            raise ValueError(
                f"Role '{role_id}' max_output_tokens must be smaller than context_window."
            )

        if system_config.generic_mode:
            if config.provider != "openrouter":
                logger.warning(
                    "Generic mode is OpenRouter-only. Normalizing role '%s' from provider=%s to OpenRouter.",
                    role_id,
                    config.provider,
                )
                config = config.model_copy(
                    update={
                        "provider": "openrouter",
                        "openrouter_model_id": config.openrouter_model_id or config.model_id,
                        "lm_studio_fallback_id": None,
                    }
                )
            elif config.lm_studio_fallback_id:
                logger.warning(
                    "Generic mode is OpenRouter-only. Dropping the local fallback for role '%s'.",
                    role_id,
                )
                config = config.model_copy(update={"lm_studio_fallback_id": None})

        previous = self._role_model_configs.get(role_id)
        if previous is None or any(
            getattr(previous, name) != getattr(config, name)
            for name in (
                "provider",
                "model_id",
                "openrouter_model_id",
                "openrouter_provider",
                "openrouter_reasoning_effort",
                "max_output_tokens",
            )
        ):
            # Changed settings start Auto reasoning effort from the highest level again.
            self._auto_effort_ceilings.pop((role_id, "role"), None)
        self._role_model_configs[role_id] = config
        self._oauth_cooldown_fallback_roles.discard(role_id)
        token_calibration.register_role(
            role_id,
            config.provider,
            (config.openrouter_model_id or config.model_id) if config.provider == "openrouter" else config.model_id,
            config.context_window,
        )

        # Set initial fallback state based on provider
        if config.provider == "openrouter" or config.provider in CLOUD_PROVIDER_IDS:
            self._role_fallback_state[role_id] = config.provider
        else:
            self._role_fallback_state[role_id] = "lm_studio"

        # Routine role registration is frequent (especially when restoring workflows).
        # Keep the details available for diagnostics without flooding normal startup logs.
        if config.provider == "openrouter":
            or_model = config.openrouter_model_id or config.model_id
            provider_str = f" via {config.openrouter_provider}" if config.openrouter_provider else ""
            fallback_str = f", fallback={config.lm_studio_fallback_id}" if config.lm_studio_fallback_id else ""
            logger.debug(f"Configured role '{role_id}': provider=openrouter, model={or_model}{provider_str}{fallback_str}")
        elif config.provider in CLOUD_PROVIDER_IDS:
            fallback_str = f", fallback={config.lm_studio_fallback_id}" if config.lm_studio_fallback_id else ""
            logger.debug(f"Configured role '{role_id}': provider={config.provider}, model={config.model_id}{fallback_str}")
        else:
            logger.debug(f"Configured role '{role_id}': provider=lm_studio, model={config.model_id}")

    def get_role_config(self, role_id: str) -> Optional[ModelConfig]:
        """Return a configured role snapshot without exposing mutable internals."""
        config = self._role_model_configs.get(role_id)
        return config.model_copy() if config is not None else None

    def set_assistant_memory_suppressed(self, owner: str, suppressed: bool) -> None:
        """Set run-scoped Assistant proof-memory suppression for one owner."""
        owner_key = str(owner or "").strip()
        if not owner_key:
            return
        if suppressed:
            self._assistant_memory_suppression_owners.add(owner_key)
        else:
            self._assistant_memory_suppression_owners.discard(owner_key)

    def _assistant_memory_is_suppressed(self) -> bool:
        """Return whether an active workflow has disabled proof-memory context."""
        return bool(self._assistant_memory_suppression_owners)

    @classmethod
    def _assistant_memory_role_is_excluded(cls, role_id: str, task_id: str, prompt: str) -> bool:
        """Return True for roles that must never receive Assistant memory context."""
        role_key = f"{role_id} {task_id}".lower()
        prompt_key = (prompt or "").lower()
        excluded_markers = (
            "assistant",
            "validator",
            "_val",
            "validation",
            "critique",
            "paper_critic",
            "redundancy",
            "checker",
            "integrity",
            "gate",
            "novelty",
            "formalization",
            "proof_form",
            "translat",
        )
        if any(marker in role_key for marker in excluded_markers):
            return True
        if "self-validation" in prompt_key or "self validation" in prompt_key:
            return True
        user_prompt_key = cls._extract_assistant_goal_hint(prompt).lower()
        if (
            "topic exploration phase" in user_prompt_key
            or "paper title exploration phase" in user_prompt_key
        ):
            return True
        if '"critique_needed"' in prompt_key or "critique_needed" in prompt_key:
            return True
        if "validate the" in prompt_key and "respond as json" in prompt_key:
            return True
        return False

    @staticmethod
    def _assistant_workflow_mode_for_role(role_id: str) -> str:
        normalized = (role_id or "").lower()
        if "manual" in normalized or "compiler_aggregator" in normalized:
            return "manual_proof_check"
        if normalized.startswith("leanoj"):
            return "leanoj"
        if normalized.startswith("compiler") or normalized.startswith("comp_"):
            return "compiler"
        if normalized.startswith("agg") or normalized.startswith("aggregator"):
            return "aggregator"
        return "autonomous"

    @staticmethod
    def _assistant_target_kind_for_role(role_id: str, task_id: str, prompt: str) -> str:
        role_key = f"{role_id} {task_id}".lower()
        prompt_key = (prompt or "").lower()
        if role_id.lower().startswith("aggregator_submitter_"):
            return "brainstorm_context"
        if "reference" in role_key:
            return "reference_selection_context"
        if "title" in role_key:
            return "title_context"
        if "topic" in role_key:
            return "topic_context"
        if "completion" in role_key:
            return "completion_review_context"
        if "certainty" in role_key or "format_selector" in role_key or "volume_organizer" in role_key:
            return "final_answer_context"
        if "path" in role_key:
            return "path_context"
        if "final_review" in role_key or "semantic" in role_key:
            return "semantic_review_context"
        if "final" in role_key:
            return "final_solver"
        if "proof" in role_key or "rigor" in role_key or "high_param" in role_key:
            return "theorem_discovery"
        if "outline" in prompt_key or "outline_complete" in prompt_key:
            return "outline_context"
        if "current document progress" in prompt_key or "construction" in role_key or "writer" in role_key:
            return "writing_context"
        return "brainstorm_context"

    @staticmethod
    def _assistant_workflow_phase_for_role(role_id: str, task_id: str, prompt: str) -> str:
        role_key = f"{role_id} {task_id}".lower()
        prompt_key = (prompt or "").lower()
        if role_id.lower().startswith("aggregator_submitter_"):
            return "brainstorm"
        if "outline" in prompt_key or "outline" in role_key:
            return "outline"
        if "construction" in role_key or "current document progress" in prompt_key:
            return "construction"
        if "review" in role_key or "red-team" in prompt_key or "red team" in prompt_key:
            return "review"
        if "rigor" in role_key or "proof" in role_key or "lemma" in role_key:
            return "proof"
        if "reference" in role_key:
            return "reference_selection"
        if "title" in role_key:
            return "title_selection"
        if "topic" in role_key:
            return "topic"
        if "completion" in role_key:
            return "completion_review"
        if "final" in role_key or "certainty" in role_key or "format_selector" in role_key or "volume" in role_key:
            return "final_answer"
        if "leanoj" in role_key:
            return "leanoj"
        return "brainstorm"

    @classmethod
    def _build_assistant_target_snapshot(cls, role_id: str, task_id: str, prompt: str) -> AssistantTargetSnapshot:
        workflow_mode = cls._assistant_workflow_mode_for_role(role_id)
        return cls._build_assistant_target_snapshot_with_overrides(
            role_id,
            task_id,
            prompt,
            workflow_mode_override=workflow_mode,
        )

    @classmethod
    def _build_assistant_target_snapshot_with_overrides(
        cls,
        role_id: str,
        task_id: str,
        prompt: str,
        *,
        workflow_mode_override: Optional[str] = None,
        run_id_override: str = "",
    ) -> AssistantTargetSnapshot:
        workflow_mode = workflow_mode_override or cls._assistant_workflow_mode_for_role(role_id)
        target_kind = cls._assistant_target_kind_for_role(role_id, task_id, prompt)
        workflow_phase = cls._assistant_workflow_phase_for_role(role_id, task_id, prompt)
        compact_prompt = cls._compact_assistant_text(prompt, cls.ASSISTANT_MEMORY_MAX_TARGET_CHARS)
        goal_hint = cls._extract_assistant_goal_hint(prompt)
        topic_hint = cls._extract_assistant_section(
            prompt,
            (
                "CURRENT BRAINSTORM TOPIC",
                "BRAINSTORM TOPIC",
                "TOPIC PROMPT",
                "CURRENT TOPIC",
                "LEANOJ PROBLEM",
                "PROBLEM",
            ),
        )
        writing_goal = cls._extract_assistant_section(
            prompt,
            (
                "YOUR TASK",
                "WRITING GOAL",
                "CURRENT PHASE",
                "PAPER TITLE",
                "THEOREM CANDIDATE",
                "TARGET THEOREM",
            ),
        )
        outline_summary = cls._extract_assistant_section(
            prompt,
            ("CURRENT OUTLINE", "OUTLINE", "VOLUME ORGANIZATION"),
        )
        draft_summary = cls._extract_assistant_section(
            prompt,
            (
                "CURRENT DOCUMENT PROGRESS",
                "CURRENT PAPER",
                "MASTER PROOF",
                "LEAN TEMPLATE",
                "CURRENT PROOF DRAFT",
                "SOURCE CONTENT",
            ),
        )
        accepted_summary = cls._extract_assistant_section(
            prompt,
            (
                "CURRENT ACCEPTED SUBMISSIONS DATABASE",
                "ACCEPTED SUBMISSIONS",
                "BRAINSTORM SUMMARY",
                "VERIFIED PROOF SUMMARIES",
                "DIRECT PROOF CONTEXT",
                "SHARED TRAINING",
            ),
        )
        rejection_feedback = cls._extract_assistant_section(
            prompt,
            (
                "REJECTION FEEDBACK",
                "RECENT REJECTIONS",
                "FAILED ATTEMPTS",
                "LEAN ERRORS",
                "EXECUTION FEEDBACK",
            ),
        )
        source_titles = cls._extract_assistant_source_titles(prompt)

        target_statement = goal_hint or topic_hint or writing_goal or f"{workflow_mode}:{target_kind}"
        is_aggregator_submitter = role_id.lower().startswith("aggregator_submitter_")
        if is_aggregator_submitter:
            # All parallel submitters in one brainstorm phase share one Assistant
            # memory target. Per-lane rejection logs and task IDs are intentionally
            # excluded so the pack refreshes for the brainstorm state, not each lane.
            compact_prompt = ""
            rejection_feedback = ""
            source_title = f"{workflow_mode}:brainstorm_submitter_pack"
            source_type = f"{workflow_mode}_brainstorm_submitters"
            source_id = "shared_brainstorm_pack"
        else:
            source_title = f"{role_id} {task_id}".strip()
            source_type = role_id
            source_id = task_id
        formal_target_kinds = {
            "proof_candidate",
            "lean_error",
            "theorem_discovery",
            "master_proof",
            "paper_claim",
        }
        uses_formal_proof_context = (
            target_kind in formal_target_kinds
            or workflow_mode == "manual_proof_check"
            or (workflow_mode == "leanoj" and target_kind == "final_solver")
        )
        return AssistantTargetSnapshot(
            workflow_mode=workflow_mode,
            target_kind=target_kind,
            workflow_phase=workflow_phase,
            active_mode=workflow_mode,
            user_prompt=goal_hint or compact_prompt,
            current_prompt_or_topic=topic_hint,
            current_submission_or_draft=compact_prompt,
            accepted_memory_summary=accepted_summary,
            writing_goal=writing_goal,
            outline_summary=outline_summary,
            paper_or_proof_draft_summary=draft_summary,
            recent_activity_summary=rejection_feedback,
            rejection_feedback=rejection_feedback,
            target_statement=target_statement,
            formal_sketch=compact_prompt,
            source_title=source_title,
            source_type=source_type,
            source_id=source_id,
            run_id=run_id_override,
            source_titles=source_titles,
            imports=["Mathlib"] if uses_formal_proof_context else [],
        )

    @classmethod
    def _compact_assistant_text(cls, value: str, max_chars: int) -> str:
        text = " ".join((value or "").split())
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "..."

    @classmethod
    def _extract_assistant_goal_hint(cls, prompt: str) -> str:
        return cls._extract_assistant_section(
            prompt,
            (
                "USER PROMPT",
                "USER COMPILER-DIRECTING PROMPT",
                "USER'S RESEARCH PROMPT",
                "USER RESEARCH PROMPT",
                "ORIGINAL USER PROMPT",
                "RESEARCH PROMPT",
                "RESEARCH GOAL",
                "USER GOAL",
                "HIGH-LEVEL RESEARCH PROMPT",
            ),
        )

    @classmethod
    def _extract_assistant_section(cls, prompt: str, headings: tuple[str, ...]) -> str:
        if not prompt:
            return ""
        lines = prompt.splitlines()
        capture: list[str] = []
        found = False
        for line in lines:
            stripped = line.strip()
            if not found:
                matched, remainder = cls._assistant_heading_match(stripped, headings)
                if not matched:
                    continue
                found = True
                if remainder:
                    capture.append(remainder)
                continue
            if cls._assistant_line_is_boundary(stripped):
                break
            capture.append(line)
        if not found:
            return ""
        text = " ".join("\n".join(capture).split())
        return cls._compact_assistant_text(text, cls.ASSISTANT_MEMORY_SUMMARY_CHARS)

    @classmethod
    def _assistant_heading_match(cls, line: str, headings: tuple[str, ...]) -> tuple[bool, str]:
        normalized_line = cls._normalize_assistant_heading(line)
        for heading in headings:
            normalized_heading = cls._normalize_assistant_heading(heading)
            if normalized_line == normalized_heading:
                return True, ""
            if normalized_line.startswith(f"{normalized_heading}:"):
                return True, line.split(":", 1)[1].strip()
        return False, ""

    @classmethod
    def _assistant_line_is_boundary(cls, line: str) -> bool:
        if not line:
            return False
        if set(line) == {"-"}:
            return True
        matched, _ = cls._assistant_heading_match(line, cls.ASSISTANT_MEMORY_SECTION_BOUNDARIES)
        return matched

    @staticmethod
    def _normalize_assistant_heading(value: str) -> str:
        text = re.sub(r"^\s*#+\s*", "", value or "").strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        text = text.rstrip(":").strip()
        return " ".join(text.upper().split())

    @classmethod
    def _extract_assistant_source_titles(cls, prompt: str) -> list[str]:
        if not prompt:
            return []
        titles: list[str] = []
        patterns = (
            r"(?im)^\s*(?:paper|source|reference)\s+title\s*:\s*(.+)$",
            r"(?im)^\s*title\s*:\s*(.+)$",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, prompt):
                title = " ".join(match.group(1).split())[:200]
                if title and title not in titles:
                    titles.append(title)
                if len(titles) >= 8:
                    return titles
        return titles

    async def _maybe_add_assistant_memory_context(
        self,
        *,
        task_id: str,
        role_id: str,
        role_config: Optional[ModelConfig],
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Any],
        workflow_mode_override: Optional[str] = None,
    ) -> tuple[List[Dict[str, Any]], str]:
        """Append non-blocking Assistant memory to eligible non-validator calls.

        Assistant memory is optional context and the first context to give way.
        Its supports are shown as outlines (never cut off) when they fit. If not,
        their Lean code is moved to retrieval and only the most relevant excerpts
        are kept beside a listing of the supports; then the listing alone is
        tried; then the block is left out. Hidden code stays offered for
        expansion. Validators, critique roles, multi-turn tool-call protocol
        conversations, and retry conversations are intentionally left untouched.
        Initial single-user messages may still receive memory before tools are
        offered to the model.
        """
        if (
            not system_config.agent_conversation_memory_enabled
            or self._assistant_memory_is_suppressed()
        ):
            return messages, ""
        if role_config is None:
            return messages, ""
        if len(messages) != 1 or messages[0].get("role") != "user":
            return messages, ""

        prompt = str(messages[0].get("content") or "")
        if not prompt or "ASSISTANT RETRIEVED " in prompt:
            return messages, ""
        if self._assistant_memory_blocked_for_role(role_id, task_id, prompt):
            return messages, ""

        snapshot = self._build_assistant_target_snapshot_with_overrides(
            role_id,
            task_id,
            prompt,
            workflow_mode_override=workflow_mode_override,
            run_id_override=await self._assistant_run_id_for_workflow(
                workflow_mode_override or self._assistant_workflow_mode_for_role(role_id)
            ),
        )
        target_hash = assistant_proof_search_coordinator.submit_target(snapshot)
        pack = assistant_proof_search_coordinator.get_latest_pack(target_hash)
        hydrate_pack_code = getattr(assistant_proof_search_coordinator, "hydrate_pack_code", None)
        if hydrate_pack_code is not None:
            pack = await hydrate_pack_code(pack)
        if not pack or not pack.results:
            return messages, ""

        augmented_prompt = await self._fit_assistant_memory(
            prompt, pack, role_config=role_config, max_tokens=max_tokens, role_id=role_id
        )
        if augmented_prompt is None:
            return messages, ""
        return [{**messages[0], "content": augmented_prompt}], target_hash

    async def _fit_assistant_memory(
        self,
        prompt: str,
        pack: Any,
        *,
        role_config: ModelConfig,
        max_tokens: Optional[int],
        role_id: str,
    ) -> Optional[str]:
        """Return the prompt with the largest Assistant memory form that fits, or None."""
        full_budget = self._role_input_budget(role_config, max_tokens, role_id)
        if full_budget is None:
            return None
        budget = full_budget - max(
            self.ASSISTANT_MEMORY_MIN_MARGIN_TOKENS,
            int(full_budget * self.ASSISTANT_MEMORY_MARGIN_RATIO),
        )

        async def tokens(text: str) -> int:
            # Counting large prompts is CPU work; keep it off the event loop.
            return await asyncio.to_thread(count_tokens, text)

        outlined = self._append_assistant_memory_block(
            prompt, await asyncio.to_thread(pack.to_memory_prompt_context)
        )
        if await tokens(outlined) <= budget:
            return outlined
        listing = self._append_assistant_memory_block(
            prompt, pack.to_memory_prompt_context(listing_only=True)
        )
        listing_tokens = await tokens(listing)
        room = min(RETRIEVAL_EVIDENCE_TOKENS, budget - listing_tokens - 200)
        source_text = pack.retrieval_source_text()
        if room >= self.ASSISTANT_MEMORY_MIN_RETRIEVAL_TOKENS and source_text:
            evidence = await self._assistant_memory_evidence(pack, source_text, room, tokens)
            if evidence.strip():
                retrieved = self._append_assistant_memory_block(
                    prompt,
                    pack.to_memory_prompt_context(listing_only=True, retrieved_excerpts=evidence),
                )
                if await tokens(retrieved) <= budget:
                    return retrieved
        if listing_tokens <= budget:
            return listing
        return None

    async def prewarm_assistant_memory_context(
        self,
        *,
        task_id: str,
        role_id: str,
        prompt: str,
        workflow_mode_override: Optional[str] = None,
    ) -> str:
        """Schedule Assistant memory for an eligible prompt before model-call preflight.

        Many workflows validate mandatory prompt size before calling
        `generate_completion()`. This helper gives those producer paths the same
        non-blocking Assistant lifecycle as normal completions, even if the
        prompt later overflows and no model call is made.
        """
        if (
            not system_config.agent_conversation_memory_enabled
            or self._assistant_memory_is_suppressed()
        ):
            return ""
        async with self._state_lock:
            role_config = self._role_model_configs.get(role_id)
        if role_config is None:
            return ""
        prompt = str(prompt or "")
        if not prompt or "ASSISTANT RETRIEVED " in prompt:
            return ""
        if self._assistant_memory_blocked_for_role(role_id, task_id, prompt):
            return ""
        snapshot = self._build_assistant_target_snapshot_with_overrides(
            role_id,
            task_id,
            prompt,
            workflow_mode_override=workflow_mode_override,
            run_id_override=await self._assistant_run_id_for_workflow(
                workflow_mode_override or self._assistant_workflow_mode_for_role(role_id)
            ),
        )
        target_hash = assistant_proof_search_coordinator.submit_target(snapshot)
        return target_hash

    async def _chat_log_scope(self, role_id: str) -> Optional["chat_logs.ChatLogRunScope"]:
        """The run a call is saved under when Save chat logs is on, else None."""
        if not chat_logs.capture_enabled():
            return None
        scope = chat_logs.current_run_scope()
        if scope is None:
            scope = await self.chat_log_scope_for_role(role_id)
        chat_logs.remember_call_scope(scope)
        return scope

    async def chat_log_scope_for_role(self, role_id: str) -> "chat_logs.ChatLogRunScope":
        """Infer the run from the role and the active workflow when no scope was set."""
        mode = _retry_workflow_mode(role_id) or "unknown"
        run_id = ""
        try:
            if mode in {"aggregator", "compiler", "manual_proof_check"}:
                # Read the manual run's ID without creating one just to name a folder.
                from backend.autonomous.memory.proof_database import manual_proof_database

                run_id = await manual_proof_database.peek_active_run_id()
            else:
                run_id = await self._assistant_run_id_for_workflow(mode)
        except Exception:
            logger.debug("Could not resolve chat-log run", exc_info=True)
        if not run_id:
            run_id = "unscoped-" + time.strftime("%Y-%m-%d")
        return chat_logs.ChatLogRunScope(mode, run_id)

    @staticmethod
    async def _assistant_run_id_for_workflow(workflow_mode: str) -> str:
        """Resolve durable workflow identity without deriving it from model prompts."""
        mode = str(workflow_mode or "").strip().lower()
        if mode in {"aggregator", "compiler", "manual_proof_check"}:
            try:
                from backend.autonomous.memory.proof_database import manual_proof_database
                return await manual_proof_database.get_or_create_active_run_id()
            except Exception:
                logger.debug("Could not resolve active manual Assistant run ID", exc_info=True)
                return ""
        if mode == "autonomous":
            try:
                from backend.autonomous.memory.session_manager import session_manager
                return str(session_manager.session_id or "").strip() if session_manager.is_session_active else ""
            except Exception:
                logger.debug("Could not resolve autonomous Assistant run ID", exc_info=True)
                return ""
        if mode == "leanoj":
            try:
                from backend.leanoj.core.leanoj_coordinator import leanoj_coordinator
                state = getattr(leanoj_coordinator, "_state", None)
                return str(getattr(state, "session_id", "") or "").strip()
            except Exception:
                logger.debug("Could not resolve LeanOJ Assistant run ID", exc_info=True)
                return ""
        return ""

    async def _prompt_cache_scope(self, role_id: str, workflow_mode_hint: Optional[str]) -> str:
        """Return the identity that keeps one role's calls on the same provider cache.

        The scope joins the exact role ID with the owning workflow run so one role's
        repeated long-prefix calls share a stable key across Stop/Start while a new
        run gets its own. The owner follows the active workflow, as retry activity
        does, because Autonomous reuses the child Aggregator/Compiler role IDs. It
        stays in-process: provider clients hash it, since run identities such as
        Autonomous session names derive from the user prompt.
        """
        workflow_mode = (
            workflow_mode_hint
            or _retry_workflow_mode(role_id)
            or self._assistant_workflow_mode_for_role(role_id)
        )
        run_id = await self._assistant_run_id_for_workflow(workflow_mode)
        return f"{role_id}\n{run_id}"

    async def _subscription_cache_kwargs(
        self,
        subscription_client: Any,
        role_id: str,
        workflow_mode_hint: Optional[str],
    ) -> Dict[str, str]:
        """Return the prompt-cache scope argument, or none for providers that do not use it."""
        if not getattr(subscription_client.profile, "uses_cache_scope", False):
            return {}
        return {"cache_scope": await self._prompt_cache_scope(role_id, workflow_mode_hint)}

    async def _assistant_memory_evidence(
        self,
        pack: Any,
        source_text: str,
        room: int,
        tokens: Callable[[str], Awaitable[int]],
    ) -> str:
        """Return retrieved excerpts of a pack's Lean code that fit ``room`` tokens.

        Excerpts are reused for the same pack, retrievals run one at a time (so
        parallel calls cannot crowd the shared index), and a slow retrieval gives
        way to the listing instead of holding up the role call.
        """
        key = (str(pack.target_hash or ""), str(pack.created_at or ""))
        failed_at = self._assistant_retrieval_failures.get(key)
        if failed_at is not None and time.monotonic() - failed_at < self.ASSISTANT_MEMORY_RETRIEVAL_FAILURE_SECONDS:
            return ""

        async def retrieve() -> str:
            async with self._assistant_retrieval_lock:
                cached = self._assistant_retrieval_cache.get(key)
                if cached is not None:
                    cached_room, cached_evidence = cached
                    if cached_room <= room or await tokens(cached_evidence) <= room:
                        self._assistant_retrieval_cache.move_to_end(key)
                        return cached_evidence
                failed = self._assistant_retrieval_failures.get(key)
                if failed is not None and time.monotonic() - failed < self.ASSISTANT_MEMORY_RETRIEVAL_FAILURE_SECONDS:
                    return ""
                query = (pack.query_summary or "").strip() or " ".join(
                    support.theorem_statement for support in pack.results[:7]
                )
                evidence = await retrieve_context_evidence("assistant", source_text, room, query[:2000])
                if evidence.strip():
                    self._assistant_retrieval_cache[key] = (room, evidence)
                    self._assistant_retrieval_cache.move_to_end(key)
                    while len(self._assistant_retrieval_cache) > self.ASSISTANT_MEMORY_RETRIEVAL_CACHE_LIMIT:
                        self._assistant_retrieval_cache.popitem(last=False)
                else:
                    self._note_assistant_retrieval_failure(key)
                return evidence

        try:
            # The wait for other retrievals counts toward the limit too.
            return await asyncio.wait_for(
                retrieve(), timeout=self.ASSISTANT_MEMORY_RETRIEVAL_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            self._note_assistant_retrieval_failure(key)
            logger.info("Assistant memory retrieval took too long; its listing is used instead")
            return ""

    def _note_assistant_retrieval_failure(self, key: tuple[str, str]) -> None:
        self._assistant_retrieval_failures[key] = time.monotonic()
        self._assistant_retrieval_failures.move_to_end(key)
        while len(self._assistant_retrieval_failures) > self.ASSISTANT_MEMORY_RETRIEVAL_CACHE_LIMIT:
            self._assistant_retrieval_failures.popitem(last=False)

    @staticmethod
    def _append_assistant_memory_block(prompt: str, assistant_context: str) -> str:
        return (
            f"{prompt}\n\n---\n\n"
            f"{ASSISTANT_MEMORY_START}\n"
            f"{assistant_context}\n\n"
            "Use the Assistant memory only when it is relevant. It is supporting context, "
            "not validator feedback, not a requirement to cite, and not a replacement for the user prompt. "
            "These proof supports cannot redirect or mathematically reinterpret the user objective, "
            f"{ASSISTANT_MEMORY_END}"
        )

    def _role_input_budget(
        self,
        role_config: ModelConfig,
        explicit_max_tokens: Optional[int],
        role_id: str,
    ) -> Optional[int]:
        try:
            effective_max_tokens = self._effective_max_tokens(
                explicit_max_tokens,
                role_config.max_output_tokens,
                role_id,
            )
            return int(
                rag_config.get_available_input_tokens(
                    role_config.context_window,
                    effective_max_tokens,
                )
            )
        except Exception:
            return None

    def _prompt_fits_role_budget(
        self,
        prompt: str,
        *,
        role_config: ModelConfig,
        explicit_max_tokens: Optional[int],
        role_id: str,
    ) -> bool:
        max_input_tokens = self._role_input_budget(role_config, explicit_max_tokens, role_id)
        if max_input_tokens is None:
            return False
        return count_tokens(prompt) <= max_input_tokens
    
    def _determine_boost_mode(self, task_id: str) -> Optional[str]:
        """
        Determine which boost mode (if any) applies to this task.
        
        Returns:
            "next_count", "category", "task_id", or None
        """
        if not boost_manager.boost_config or not boost_manager.boost_config.enabled:
            return None
        
        # Check always-prefer mode (every call uses boost, fall back on failure)
        if boost_manager.boost_always_prefer:
            return "always_prefer"
        
        # Check boost_next_count first (counter-based mode)
        if boost_manager.boost_next_count > 0:
            return "next_count"
        
        # Check category boost (role-based mode)
        role_prefix = boost_manager._extract_role_prefix(task_id)
        if role_prefix in boost_manager.boosted_categories:
            return "category"
        
        # Check exact task ID (legacy per-task mode)
        if task_id in boost_manager.boosted_task_ids:
            return "task_id"
        
        return None

    async def generate_completion(
        self,
        task_id: str,
        role_id: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature_variant: int = 0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a completion, optionally wrapping the role with Supercharge.

        ``temperature_variant`` 0 sends the role's own temperature (none by default);
        a duplicate copy of a model passes 1, 2, ... to be spread from it.
        ``_moto_wolfram_use`` ("research" or "lean") lets this role check calculations
        with Wolfram Alpha while it is enabled; otherwise the call is unchanged.
        """
        wolfram_use = str(kwargs.pop("_moto_wolfram_use", "") or "")
        if wolfram_use and wolfram_use not in WOLFRAM_USES:
            raise ValueError(f"Unknown Wolfram use '{wolfram_use}'.")
        if "temperature" in kwargs:
            raise TypeError(
                "generate_completion() no longer takes 'temperature': each role sends its "
                "configured temperature. Pass temperature_variant for a duplicate copy instead."
            )
        disable_supercharge = bool(kwargs.pop("_moto_disable_supercharge", False))
        # Stays in kwargs: the routed call also reads it to scope a provider prompt-cache key.
        assistant_workflow_mode_override = kwargs.get("_moto_assistant_workflow_mode")
        async with self._state_lock:
            role_config = self._role_model_configs.get(role_id)

        if role_config is None:
            raise ProviderRepairRequiredError(
                provider="unconfigured",
                provider_label="Model routing",
                role_id=role_id,
                model=model,
                reason="role_not_configured",
                message=(
                    f"Model role '{role_id}' is not configured. "
                    "MOTO refused to guess a provider route."
                ),
                terminal_guidance=(
                    "Configure this role with explicit provider, model, context-window, "
                    "and max-output settings before retrying the workflow."
                ),
                task_id=task_id,
            )

        messages, assistant_memory_target_hash = await self._maybe_add_assistant_memory_context(
            task_id=task_id,
            role_id=role_id,
            role_config=role_config,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            workflow_mode_override=assistant_workflow_mode_override,
        )

        supercharge_enabled = bool(getattr(role_config, "supercharge_enabled", False)) and not disable_supercharge
        uses_tools = bool(tools) or tool_choice is not None
        # A conversation that already holds tool turns keeps its exact turns too,
        # even on a final turn sent without tools.
        tool_conversation = uses_tools or any(
            message.get("role") == "tool" or message.get("tool_calls") for message in messages
        )
        if tool_conversation and offers_proof_expansion(messages):
            # An expansion request could not be served here, so offered proofs are
            # shown in full where they fit and every offer is closed.
            messages = await self._inline_offered_proofs(
                messages, role_config=role_config, max_tokens=max_tokens, role_id=role_id
            )

        async def generate_once(call_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
            return await self._generate_completion_once(
                task_id=task_id,
                role_id=role_id,
                model=model,
                messages=call_messages,
                temperature_variant=temperature_variant,
                max_tokens=max_tokens,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                **kwargs
            )

        # A caller running its own tool conversation is never given a second tool.
        if tool_conversation:
            wolfram_use = ""

        async def generate_answer(call_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
            # Tool-call conversations need exact assistant/tool turn pairing, so keep them single-shot.
            if not supercharge_enabled or tool_conversation:
                return await self._generate_role_answer(
                    wolfram_use=wolfram_use,
                    role_config=role_config,
                    task_id=task_id,
                    role_id=role_id,
                    model=model,
                    messages=call_messages,
                    temperature_variant=temperature_variant,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    **kwargs
                )
            return await self._generate_supercharged_completion(
                task_id=task_id,
                role_id=role_id,
                model=model,
                messages=call_messages,
                role_config=role_config,
                temperature_variant=temperature_variant,
                max_tokens=max_tokens,
                response_format=response_format,
                wolfram_use=wolfram_use,
                **kwargs
            )

        response = await generate_answer(messages)
        # A model shown a proof outline may ask to view its hidden Lean code.
        # Tool-call conversations keep their exact turns and are left alone.
        if not tool_conversation and offers_proof_expansion(messages):
            response = await resolve_proof_expansions(
                ExpansionCall(
                    task_id=task_id,
                    role_id=role_id,
                    model=model,
                    messages=messages,
                    generate=generate_answer,
                    generate_review=generate_once,
                    fits=lambda text: self._prompt_fits_role_budget(
                        text,
                        role_config=role_config,
                        explicit_max_tokens=max_tokens,
                        role_id=role_id,
                    ),
                    response_text=self._response_text,
                    broadcast=self._broadcast,
                    route_fields=self._role_activity_route_fields(
                        role_id, model=model, task_id=task_id
                    ),
                ),
                response,
            )
        if assistant_memory_target_hash:
            assistant_proof_search_coordinator.mark_pack_consumed_by_solver(
                assistant_memory_target_hash,
                role_id=role_id,
                task_id=task_id,
            )
        return response

    def _route_offers_tools(self, role_id: str, role_config: ModelConfig, boost_mode: str) -> bool:
        """False when the route this call will use is known not to take tool calls."""
        boost_config = boost_manager.boost_config
        if boost_mode != "__none__" and boost_config:
            return openrouter_offers_tools(boost_config.boost_model_id, boost_config.boost_provider)
        provider, model = role_config.provider, role_config.model_id
        if (
            provider != "lm_studio"
            and role_config.lm_studio_fallback_id
            and self._role_fallback_state.get(role_id) == "lm_studio"
        ):
            # The role has moved to its local fallback, which now answers its calls.
            provider, _, model, _ = _local_fallback_route(role_config.lm_studio_fallback_id)
        elif provider == "openrouter":
            return openrouter_offers_tools(
                role_config.openrouter_model_id or model, role_config.openrouter_provider
            )
        client = get_api_key_subscription_client(provider)
        offers_tools = getattr(client, "offers_tools", None)
        return bool(offers_tools(model)) if callable(offers_tools) else True

    async def _generate_role_answer(
        self,
        *,
        wolfram_use: str,
        role_config: ModelConfig,
        task_id: str,
        role_id: str,
        messages: List[Dict[str, Any]],
        **call: Any,
    ) -> Dict[str, Any]:
        """One role answer, letting an opted-in role query Wolfram Alpha first.

        The tool turns stay inside this answer: Supercharge, proof expansion, and
        the caller see only the final reply. The tool is optional context, so it is
        left out when it is disabled, the route takes no tools, or its turns do not
        fit, and a failed tool conversation is answered once without it. Provider
        failures keep their own recovery path.
        """
        async def plain() -> Dict[str, Any]:
            return await self._generate_completion_once(
                task_id=task_id, role_id=role_id, messages=messages, **call
            )

        if not wolfram_use or not wolfram_tool_available():
            return await plain()
        # Every turn of one answer keeps the same Boost decision and counts once.
        boost_mode = str(
            call.get("_moto_force_boost_mode") or self._determine_boost_mode(task_id) or "__none__"
        )
        call["_moto_force_boost_mode"] = boost_mode
        if not self._route_offers_tools(role_id, role_config, boost_mode):
            return await plain()

        from backend.shared.wolfram_alpha_client import get_wolfram_client

        budget = self._role_input_budget(role_config, call.get("max_tokens"), role_id)
        responses: List[Dict[str, Any]] = []
        query_count = 0
        turn_call = {
            **{key: value for key, value in call.items() if key not in {"tools", "tool_choice"}},
            "_moto_consume_boost_count": False,
            # A tool turn can always shrink to the plain prompt, so a context rejection
            # comes back here instead of moving the conversation to a local fallback.
            "_moto_context_shed_pending": True,
        }

        async def generate(
            turn_messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]
        ) -> Dict[str, Any]:
            text = wolfram_conversation_text(turn_messages, tools)
            # Counting large prompts is CPU work; keep it off the event loop.
            if budget is None or await asyncio.to_thread(count_tokens, text) > budget:
                raise WolframContextFull("The Wolfram Alpha conversation does not fit the role's input budget.")
            response = await self._generate_completion_once(
                task_id=task_id, role_id=role_id, messages=turn_messages, tools=tools, **turn_call
            )
            responses.append(response)
            return response

        async def count_query(_query: str, _purpose: str, _result: str, calls_used: int) -> None:
            nonlocal query_count
            query_count = calls_used

        async def announce() -> None:
            if query_count:
                await self._announce_wolfram_use(
                    role_id=role_id,
                    task_id=task_id,
                    model=str(call.get("model") or ""),
                    query_count=query_count,
                    response=responses[-1],
                )

        try:
            response, _audit = await run_wolfram_tool_loop(
                messages=with_wolfram_guidance(messages, wolfram_use),
                generate=generate,
                tool_schema=WOLFRAM_ROLE_TOOL_SCHEMA,
                client=get_wolfram_client(),
                max_calls=WOLFRAM_MAX_CALLS_PER_SUBMISSION,
                on_query=count_query,
            )
        except (WolframContextFull, WolframFinalizationError, ProviderContextLengthError) as exc:
            logger.info(
                "Role '%s' task '%s' is answered without Wolfram Alpha: %s",
                role_id, task_id, type(exc).__name__,
            )
            await announce()
            return self._with_answer_usage(await plain(), responses)
        except Exception as exc:
            if self.is_provider_failure(exc):
                raise
            logger.warning(
                "Wolfram Alpha tool conversation failed for role '%s' (%s); answering without it",
                role_id, redact_log_text(exc, 240),
            )
            await announce()
            return self._with_answer_usage(await plain(), responses)
        await self._consume_boost_next_for_reply(
            response, boost_mode, bool(call.get("_moto_consume_boost_count", True))
        )
        await announce()
        return self._with_answer_usage(response, responses[:-1])

    def _with_answer_usage(
        self, response: Dict[str, Any], earlier: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Report the earlier model turns behind this answer in its usage metadata."""
        if earlier and isinstance(response, dict):
            response[self.CALL_METADATA_KEY] = {
                **self.extract_call_metadata(response),
                "answer_usage": self._combined_call_usage([*earlier, response]),
            }
        return response

    def _combined_call_usage(self, responses: List[Dict[str, Any]]) -> Dict[str, Optional[int]]:
        usages = [self.extract_call_usage(response) for response in responses]
        return {
            "model_calls": sum(usage.get("model_calls") or 1 for usage in usages),
            **{
                name: None if any(usage.get(name) is None for usage in usages)
                else sum(usage[name] for usage in usages)
                for name in ("input_tokens", "output_tokens")
            },
        }

    async def _announce_wolfram_use(
        self, *, role_id: str, task_id: str, model: str, query_count: int, response: Dict[str, Any]
    ) -> None:
        """One Live Activity row per answer that used Wolfram Alpha; counts only.

        The row names the route that asked, which may be Boost or a fallback.
        """
        noun = "calculation" if query_count == 1 else "calculations"
        metadata = self.extract_call_metadata(response)
        model = str(metadata.get("effective_model") or model)
        payload = {
            **self._role_activity_route_fields(
                role_id,
                model=model,
                task_id=task_id,
                provider=str(metadata.get("effective_provider") or ""),
                route_kind="boost" if metadata.get("boosted") else "",
            ),
            "event_id": f"{WOLFRAM_TOOL_USED_EVENT}:{task_id}:{uuid.uuid4().hex[:12]}",
            "role_id": role_id,
            "task_id": task_id,
            "model": model,
            "query_count": query_count,
            "max_calls": WOLFRAM_MAX_CALLS_PER_SUBMISSION,
            "message": f"Wolfram Alpha: the model checked {query_count} {noun} for this answer.",
        }
        try:
            await self._broadcast(WOLFRAM_TOOL_USED_EVENT, payload)
        except Exception as exc:
            logger.debug("Wolfram activity broadcast failed (non-fatal): %s", exc)

    async def _inline_offered_proofs(
        self,
        messages: List[Dict[str, Any]],
        *,
        role_config: ModelConfig,
        max_tokens: Optional[int],
        role_id: str,
    ) -> List[Dict[str, Any]]:
        """Show offered proofs in full for a call that cannot expand them.

        Each message is fitted on its own against the role budget less a share
        kept free for later tool turns, so a message shows the same proofs the
        same way on every turn it is sent.
        """
        updated = list(messages)
        budget = self._role_input_budget(role_config, max_tokens, role_id)
        limit = int(budget * (1 - self.TOOL_CONVERSATION_HEADROOM_RATIO)) if budget else 0

        def fits(candidate: str) -> bool:
            return limit > 0 and count_tokens(candidate) <= limit

        for index, message in enumerate(updated):
            content = message.get("content")
            if not isinstance(content, str) or "[end of proof pf_" not in content:
                continue

            # Counting large prompts is CPU work; keep it off the event loop.
            inlined = await asyncio.to_thread(inline_full_proofs, content, fits)
            updated[index] = {**message, "content": inlined}
        return updated

    def _role_activity_route_fields(
        self, role_id: str, *, model: str, task_id: str, provider: str = "", route_kind: str = ""
    ) -> Dict[str, str]:
        """Route identity for a role's own activity rows; empty when unknown."""
        try:
            fields = dict(self.route_identity_for_role(
                role_id, model=model, task_id=task_id, provider=provider, route_kind=route_kind
            ))
        except Exception:
            fields = {}
        # A manual proof check's role carries its source so the row reaches that feed.
        return {**self._role_activity_source_fields(role_id), **fields}

    @staticmethod
    def _response_text(response: Dict[str, Any]) -> str:
        """Extract assistant text from an OpenAI-compatible completion response."""
        return extract_response_text(response, context="api_client_manager")

    @staticmethod
    def _response_hit_output_limit(response: Any) -> bool:
        choices = response.get("choices") if isinstance(response, dict) else None
        return bool(choices) and choice_hit_output_limit(choices[0])

    @staticmethod
    def _is_expansion_request(text: str) -> bool:
        try:
            return parse_expansion_request(text) is not None
        except Exception:
            return False

    def _supercharge_validator_role(self, role_id: str) -> str:
        """The configured workflow Validator that checks this role's Supercharge answers.

        A role that is itself its workflow's Validator, or whose Validator is not
        configured, is checked by its own route.
        """
        for candidate in supercharge_validator_candidates(role_id):
            if candidate in self._role_model_configs:
                return candidate
        return role_id

    async def _messages_token_count(self, messages: List[Dict[str, Any]]) -> int:
        text = "\n".join(
            str(message.get("content") or "") for message in messages if isinstance(message, dict)
        )
        return await asyncio.to_thread(count_tokens, text)

    def _supercharge_context_error(
        self, *, role_id: str, task_id: str, role_config: ModelConfig, required: int
    ) -> ProviderContextLengthError:
        return ProviderContextLengthError(
            "The Supercharge prompt for this role does not fit its configured input budget "
            "even with only the newest validator feedback.",
            route=ProviderRouteIdentity(
                provider=role_config.provider,
                model=role_config.model_id,
                role_id=role_id,
                task_id=task_id,
                configured_provider=role_config.provider,
                configured_model=role_config.model_id,
            ),
            required_tokens=required,
            context_window=role_config.context_window,
        )

    async def _fit_supercharge_validation_prompt(
        self,
        *,
        validator_role: str,
        task_text: str,
        current_answer: Optional[str],
        candidate_answer: Optional[str],
        accepted_count: int,
        depth: int,
    ) -> Optional[str]:
        """The Validator prompt within the Validator's input budget, or None.

        The whole task is shown when it fits; otherwise its working context is
        shortened in the middle (labelled), while both answers stay whole.
        """
        validator_config = self._role_model_configs[validator_role]
        budget = self._role_input_budget(validator_config, None, validator_role)

        def build(text: str) -> str:
            return build_supercharge_validation_prompt(
                task_text=text,
                current_answer=current_answer,
                candidate_answer=candidate_answer,
                accepted_count=accepted_count,
                depth=depth,
            )

        prompt = build(task_text)
        if budget is None:
            return prompt
        tokens = await asyncio.to_thread(count_tokens, prompt)
        keep_chars = len(task_text)
        while tokens > budget:
            if keep_chars <= self.SUPERCHARGE_MIN_TASK_CHARS:
                return None
            # Scale the kept task text by the share of the budget still missing.
            keep_chars = max(
                self.SUPERCHARGE_MIN_TASK_CHARS,
                int(keep_chars * min(0.9, budget / max(tokens, 1))),
            )
            prompt = build(shorten_supercharge_task_text(task_text, keep_chars))
            tokens = await asyncio.to_thread(count_tokens, prompt)
        return prompt

    async def _supercharge_wait_after_unusable_reply(self, role_id: str, in_a_row: int) -> None:
        """Stop-aware pause before asking again after replies with no usable answer."""
        delay = contract_retry_delay_seconds(in_a_row)
        if not delay:
            return
        fields = self.route_identity_for_role(role_id)
        await self.emit_and_wait_for_retry(
            merge_route_identity(
                {
                    "role_id": role_id,
                    "retry_attempt": in_a_row,
                    "retry_after_seconds": delay,
                    "retry_layer": "workflow",
                    "reason": "supercharge_unusable_reply",
                    "message": with_route_identity(
                        f"Supercharge got {in_a_row} replies in a row with no usable answer "
                        "(empty, cut off at the output limit, or asking to view a proof); "
                        f"waiting {delay} seconds before asking again. This is not a rejection.",
                        fields,
                    ),
                },
                fields,
            ),
            role_id=role_id,
        )

    async def _supercharge_validate(
        self,
        *,
        validator_role: str,
        task_id: str,
        prompt: str,
        boost_kwargs: Dict[str, Any],
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """One workflow-Validator decision on a Supercharge step.

        A reply that breaks the JSON contract gets one bounded retry; after that
        the same decision is asked again (operational activity, backoff through
        the shared retry seam, never capped). Contract failures are never
        semantic rejections.
        """
        from backend.autonomous.agents.output_contract import report_model_output_contract_failure

        validator_config = self._role_model_configs[validator_role]
        budget = self._role_input_budget(validator_config, None, validator_role)
        consecutive_failures = 0
        attempt = 0
        while True:
            attempt += 1
            call_task_id = task_id if attempt == 1 else f"{task_id}_reask_{attempt}"
            response = await self._generate_completion_once(
                task_id=call_task_id,
                role_id=validator_role,
                model=validator_config.model_id,
                messages=[{"role": "user", "content": prompt}],
                **boost_kwargs,
            )
            text = self._response_text(response)
            repairs: List[Any] = []
            try:
                accepted, reasoning = parse_supercharge_validation(text, role=validator_role, repairs=repairs)
            except ModelOutputContractError as first_error:
                retry_prompt = build_supercharge_validation_retry_prompt(prompt, text, first_error)
                if budget is not None and await asyncio.to_thread(count_tokens, retry_prompt) > budget:
                    retry_prompt = build_supercharge_validation_retry_prompt(prompt, "", first_error)
                response = await self._generate_completion_once(
                    task_id=f"{call_task_id}_retry",
                    role_id=validator_role,
                    model=validator_config.model_id,
                    messages=[{"role": "user", "content": retry_prompt}],
                    **boost_kwargs,
                )
                repairs = []
                try:
                    accepted, reasoning = parse_supercharge_validation(
                        self._response_text(response), role=validator_role, repairs=repairs
                    )
                except ModelOutputContractError as retry_error:
                    consecutive_failures += 1
                    await report_model_output_contract_failure(
                        validator_role,
                        retry_error,
                        task_id=call_task_id,
                        model=validator_config.model_id,
                        outcome="MOTO asks the validator for this Supercharge decision again.",
                    )
                    await wait_after_repeated_contract_failure(
                        validator_role, consecutive_failures, should_stop=lambda: False
                    )
                    continue
            await report_model_output_normalizations(
                validator_role, repairs, task_id=call_task_id, model=validator_config.model_id
            )
            return accepted, reasoning, response

    async def _generate_supercharged_completion(
        self,
        task_id: str,
        role_id: str,
        model: str,
        messages: List[Dict[str, str]],
        role_config: ModelConfig,
        temperature_variant: int = 0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        wolfram_use: str = "",
        **kwargs
    ) -> Dict[str, Any]:
        """Successive answers until the role's Acceptance Depth is accepted.

        The role answers; the workflow's Validator accepts or rejects it with
        feedback. The role then writes a further answer that explores past the
        current accepted one, or asks to keep it, and the Validator reviews that
        too. Every step runs one after another, so each sees what came before.
        The newest five rejections (each with its attempt) are shown back to the
        role, oldest dropped first when the prompt does not fit. The call returns
        the latest accepted answer once the depth is reached.
        """
        depth = normalize_supercharge_acceptance_depth(role_config.supercharge_acceptance_depth)
        validator_role = self._supercharge_validator_role(role_id)
        boost_mode = self._determine_boost_mode(task_id)
        boost_kwargs: Dict[str, Any] = {
            "_moto_force_boost_mode": boost_mode if boost_mode else "__none__",
            "_moto_consume_boost_count": False,
            "_moto_strict_boost": bool(boost_mode),
        }

        logger.info(
            "Supercharge enabled for role '%s' task '%s' (acceptance depth %s, validator '%s')%s",
            role_id,
            task_id,
            depth,
            validator_role,
            f" using boost mode '{boost_mode}'" if boost_mode else "",
        )

        budget = self._role_input_budget(role_config, max_tokens, role_id)
        base_tokens = await self._messages_token_count(messages) if budget is not None else 0
        # Validators never receive Assistant memory context.
        task_text = render_supercharge_task_messages(supercharge_without_assistant_memory(messages))
        stopped_early = ""
        role_responses: List[Dict[str, Any]] = []
        validator_calls = 0
        accepted_count = 0
        current_response: Optional[Dict[str, Any]] = None
        current_answer: Optional[str] = None
        rejections: List[SuperchargeRejection] = []
        unusable_in_a_row = 0
        step = 0

        while accepted_count < depth:
            step += 1

            def build_instruction(feedback: Tuple[SuperchargeRejection, ...]) -> str:
                return build_supercharge_step_instruction(
                    accepted_count=accepted_count,
                    depth=depth,
                    current_answer=current_answer,
                    feedback=feedback,
                )

            if budget is None:
                instruction = build_instruction(newest_supercharge_feedback(rejections))
            else:
                fit = await asyncio.to_thread(
                    fit_prompt_with_feedback,
                    rejections,
                    build_prompt=build_instruction,
                    available_tokens=max(budget - base_tokens, 0),
                    max_entries=SUPERCHARGE_MAX_FEEDBACK_ENTRIES,
                )
                if not fit.fits:
                    if current_response is not None:
                        stopped_early = "role_context"
                        break
                    raise self._supercharge_context_error(
                        role_id=role_id,
                        task_id=task_id,
                        role_config=role_config,
                        required=base_tokens + fit.prompt_tokens,
                    )
                instruction = fit.prompt

            response = await self._generate_role_answer(
                wolfram_use=wolfram_use,
                role_config=role_config,
                task_id=f"{task_id}_supercharge_step_{step}",
                role_id=role_id,
                model=model,
                messages=[*messages, {"role": "user", "content": instruction}],
                temperature_variant=temperature_variant,
                max_tokens=max_tokens,
                response_format=response_format,
                **boost_kwargs,
                **kwargs
            )
            role_responses.append(response)
            raw_text = self._response_text(response)
            keep = current_answer is not None and is_supercharge_keep_request(raw_text)
            answer = None if keep else visible_supercharge_answer(raw_text)

            if not keep and (
                not answer
                or self._response_hit_output_limit(response)
                or self._is_expansion_request(raw_text)
            ):
                if current_answer is None:
                    # Nothing accepted yet: the caller's own handling applies to an
                    # empty, cut-off, or proof-expansion reply, as without Supercharge.
                    return response
                unusable_in_a_row += 1
                rejections.append(
                    SuperchargeRejection(
                        attempt_number=step,
                        kind="unusable",
                        attempt_text="",
                        feedback=(
                            "The reply had no usable answer (it was empty, cut off, or asked to "
                            "view a proof, which is not available while refining). Reply with a "
                            "complete answer or the exact keep reply."
                        ),
                    )
                )
                await self._supercharge_wait_after_unusable_reply(role_id, unusable_in_a_row)
                continue
            unusable_in_a_row = 0

            prompt = await self._fit_supercharge_validation_prompt(
                validator_role=validator_role,
                task_text=task_text,
                current_answer=current_answer,
                candidate_answer=answer,
                accepted_count=accepted_count,
                depth=depth,
            )
            if prompt is None:
                # The answers alone outgrow the Validator's context: keep the latest
                # accepted answer, or this unreviewed one when none was accepted yet.
                stopped_early = "validator_context"
                if current_response is None:
                    current_response = response
                break
            accepted, reasoning, _validator_response = await self._supercharge_validate(
                validator_role=validator_role,
                task_id=f"{task_id}_supercharge_validation_{step}",
                prompt=prompt,
                boost_kwargs=boost_kwargs,
            )
            validator_calls += 1
            if accepted:
                accepted_count += 1
                if not keep:
                    current_response = response
                    current_answer = answer
                logger.info(
                    "Supercharge step %s for role '%s' accepted (%s of %s)%s",
                    step, role_id, accepted_count, depth, " as a keep" if keep else "",
                )
            else:
                rejections.append(
                    SuperchargeRejection(
                        attempt_number=step,
                        kind="keep" if keep else "answer",
                        attempt_text="" if keep else answer,
                        feedback=bounded_supercharge_feedback(reasoning),
                    )
                )
                logger.info(
                    "Supercharge step %s for role '%s' rejected%s",
                    step, role_id, " (keep request)" if keep else "",
                )

        if stopped_early:
            logger.warning(
                "Supercharge for role '%s' task '%s' ended after %s of %s accepted answers: "
                "the next step did not fit the %s context window.",
                role_id, task_id, accepted_count, depth,
                "Validator's" if stopped_early == "validator_context" else "role's",
            )
        final_response = current_response
        answer_usage = self._combined_call_usage(role_responses)
        metadata = self.extract_call_metadata(final_response)
        if boost_mode == "next_count" and metadata.get("boosted"):
            await boost_manager.consume_boost_count()

        if isinstance(final_response, dict):
            final_response[self.CALL_METADATA_KEY] = {
                **metadata,
                "supercharged": True,
                "supercharge_acceptance_depth": depth,
                "supercharge_steps": len(role_responses),
                "supercharge_validator_role": validator_role,
                "supercharge_validator_calls": validator_calls,
                "supercharge_accepted_answers": accepted_count,
                **({"supercharge_stopped_early": stopped_early} if stopped_early else {}),
                # Usage of every call this role made behind the one answer.
                "answer_usage": answer_usage,
            }
        return final_response

    async def _generate_completion_once(
        self,
        task_id: str,
        role_id: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature_variant: int = 0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a completion using the appropriate API.
        
        Routing logic:
        1. Check if task should use boost (via should_use_boost) → Use boost OpenRouter model
        2. Check role fallback state:
           - If "openrouter" and not fallen back → Try OpenRouter
           - If "lm_studio" or fallen back → Use LM Studio
        3. On OpenRouter credit exhaustion → Fall back to LM Studio permanently
        
        Args:
            task_id: Task ID to check boost state
            role_id: Role identifier for fallback tracking
            model: Model identifier (LM Studio format)
            messages: Chat messages
            temperature_variant: 0 for the role's own temperature, or a spread copy
            max_tokens: Maximum tokens to generate
            response_format: Optional response format
            **kwargs: Additional arguments
            
        Returns:
            API response dict
        """
        # Filled by the call: the messages it last sent and any reply it may hand back.
        progress: Dict[str, Any] = {}
        try:
            call = self._complete_with_auto_effort_step_down(
                task_id=task_id,
                role_id=role_id,
                progress=progress,
                call_kwargs={
                    "model": model,
                    "messages": messages,
                    "temperature_variant": temperature_variant,
                    "max_tokens": max_tokens,
                    "response_format": response_format,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    **kwargs,
                },
            )
            try:
                response = await self._with_role_max_call_time(
                    call,
                    task_id=task_id,
                    role_id=role_id,
                    model=model,
                )
            except RetryableProviderError as error:
                last = progress.get("last_cut_off")
                if error.reason != "max_call_time_exceeded" or last is None:
                    raise
                # Max call time stopped a resend: the earlier cut-off reply goes back
                # so the caller's own handling runs instead of a repeated timeout.
                response = await self._hand_back_output_cut_off(
                    last, role_id=role_id, task_id=task_id, stopped_by="max_call_time"
                )
            last = progress.get("last_cut_off")
            # Measure against the messages that produced the reply going back.
            sent_messages = (
                last["sent_messages"] if last is not None and response is last["response"]
                else progress.get("sent_messages", messages)
            )
            self._schedule_token_measurement(
                response,
                sent_messages,
                role_id=role_id,
                uses_tools=bool(tools) or tool_choice is not None,
            )
            return response
        except (ProviderRouteError, ProviderContextLengthError) as error:
            if error.route.role_id == role_id and error.route.task_id == task_id:
                raise
            route_kind = error.route.route_kind
            if error.route.provider == "lm_studio":
                configured = self._role_model_configs.get(role_id)
                if configured and configured.provider != "lm_studio":
                    route_kind = "fallback"
            configured = self._role_model_configs.get(role_id)
            raise error.with_route_context(
                role_id=role_id,
                task_id=task_id,
                route_kind=route_kind,
                configured_provider=configured.provider if configured else "",
                configured_model=configured.model_id if configured else model,
            ) from error

    async def _with_role_max_call_time(
        self,
        call: Awaitable[Dict[str, Any]],
        *,
        task_id: str,
        role_id: str,
        model: str,
    ) -> Dict[str, Any]:
        """Await one role call, stopping it after the role's optional Max call time.

        Off (None) awaits the call unchanged. A stopped call raises a retryable
        provider error so the owning workflow takes its normal stop-aware retry
        path; an outer cancellation (user Stop) still propagates unchanged.
        """
        configured = self._role_model_configs.get(role_id)
        limit = getattr(configured, "max_call_seconds", None) if configured else None
        if not limit:
            return await call
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            return await asyncio.wait_for(call, timeout=limit)
        except asyncio.TimeoutError as error:
            # The clock may tick slightly early on Windows, so allow a little slack.
            if loop.time() - started < limit - min(1.0, limit / 2):
                # A timeout raised by the call itself, not by the Max call time.
                raise
            provider = configured.provider
            configured_model = configured.model_id or model
            raise RetryableProviderError(
                provider=provider,
                provider_label=provider_display_label(provider),
                role_id=role_id,
                model=configured_model,
                reason="max_call_time_exceeded",
                message=(
                    f"The call was stopped after {int(limit)} s by this role's Max call time "
                    "and will be retried. The stopped call may still be billed by the provider."
                ),
                task_id=task_id,
                configured_provider=provider,
                configured_model=configured_model,
                configured_host_provider=configured.openrouter_provider,
            ) from error

    @staticmethod
    def _call_reasoning_effort(
        configured: Optional[str],
        *,
        override: Optional[str],
        auto_step: Optional[str],
    ) -> Optional[str]:
        """Effort one route requests: a caller override, else an Auto step-down, else its setting.

        A step-down only ever replaces ``auto``, so it never changes an effort the
        user chose.
        """
        if override is not None:
            return override
        if auto_step and is_auto_effort(configured):
            return auto_step
        return configured

    def _remembered_auto_effort_steps(self, role_id: str) -> Dict[str, str]:
        """Lower efforts this role's Auto routes already stepped down to."""
        steps: Dict[str, str] = {}
        role_step = self._auto_effort_ceilings.get((role_id, "role"))
        if role_step:
            steps["role"] = role_step["effort"]
        boost_step = self._auto_effort_ceilings.get((role_id, "boost"))
        boost_config = boost_manager.boost_config
        if boost_step and boost_config and boost_step["model"] == boost_config.boost_model_id:
            steps["boost"] = boost_step["effort"]
        return steps

    def _remember_auto_effort_step(self, role_id: str, scope: str, *, model: str, effort: str) -> None:
        key = (role_id, scope)
        self._auto_effort_ceilings[key] = {"model": model, "effort": effort}
        self._auto_effort_ceilings.move_to_end(key)
        while len(self._auto_effort_ceilings) > self.AUTO_EFFORT_CEILING_LIMIT:
            self._auto_effort_ceilings.popitem(last=False)

    @staticmethod
    def _reply_cut_off_before_answer(response: Any) -> bool:
        """True when a reply stopped at the output limit with no answer and no tool call."""
        if not isinstance(response, dict):
            return False
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return False
        if not choice_hit_output_limit(choices[0]):
            return False
        message = choices[0].get("message")
        if not isinstance(message, dict) or message.get("tool_calls"):
            return False
        return not extract_response_text(response).strip()

    async def _complete_with_auto_effort_step_down(
        self,
        *,
        task_id: str,
        role_id: str,
        call_kwargs: Dict[str, Any],
        progress: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run one routed call; resend it while a reply runs out of output before any answer.

        A reply that reaches its output limit before writing any answer spent the
        whole allowance thinking. Every resend carries a note asking the model to
        reach its answer sooner. Under ``auto`` the request is sent again at the
        next lower effort the route offers, and the role keeps that level until
        its settings change. An effort the user chose, a caller's override, and
        routes with no effort setting are never lowered: those (and Auto once no
        lower level is left) keep being resent with the note only, without a
        limit, until an answer arrives or the call is stopped. A resend that
        fails, no longer fits the context, or is stopped by Max call time hands
        back the earlier cut-off reply, with one Live Activity line saying what
        happened.

        ``progress`` receives the messages last sent and the cut-off reply that
        would go back, so a Max call time stop can still hand that reply back.
        """
        progress = progress if progress is not None else {}
        override = call_kwargs.get("_moto_reasoning_effort_override")
        # Every resend keeps the Boost decision of the first send, and a Boost
        # Next count is used once for the reply that goes back, never for a
        # discarded cut-off reply. A caller that already pinned Boost (Supercharge,
        # translation) or consumes the count itself keeps that ownership.
        call_kwargs = dict(call_kwargs)
        consume_boost_count = call_kwargs.pop("_moto_consume_boost_count", True)
        # A caller held to one model call (Assistant selection) sets this to 0.
        note_retry_limit = call_kwargs.pop(
            "_moto_output_cut_off_note_retries", self.OUTPUT_CUT_OFF_NOTE_RETRIES
        )
        boost_mode = call_kwargs.get("_moto_force_boost_mode")
        if boost_mode is None:
            boost_mode = self._determine_boost_mode(task_id) or "__none__"
            call_kwargs["_moto_force_boost_mode"] = boost_mode
        steps = {} if override is not None else self._remembered_auto_effort_steps(role_id)
        step_number = 0
        note_retries = 0
        # Noted resends the model actually answered (still with no answer).
        note_asks = 0
        # The latest cut-off, handed back if a resend fails or no longer fits.
        last_cut_off: Optional[Dict[str, Any]] = None
        # One correlation for this call's resends; each resend is its own attempt.
        correlation_id = f"auto-effort-step-down:{uuid.uuid4().hex}"
        while True:
            routed_kwargs = dict(call_kwargs)
            if steps:
                routed_kwargs["_moto_auto_effort_steps"] = dict(steps)
            if step_number:
                routed_kwargs["messages"] = self._with_output_cut_off_note(call_kwargs.get("messages"))
            progress["sent_messages"] = routed_kwargs.get("messages")
            response: Optional[Dict[str, Any]] = None
            truncation: Optional[BaseException] = None
            log_scope = await self._chat_log_scope(role_id)
            log_started_at = chat_logs.utc_now_iso() if log_scope is not None else ""
            try:
                response = await self._generate_completion_once_routed(
                    task_id=task_id,
                    role_id=role_id,
                    **routed_kwargs,
                )
            except BaseException as error:
                if log_scope is not None:
                    await chat_logs.chat_log_recorder.record_model_call(
                        scope=log_scope,
                        role_id=role_id,
                        task_id=task_id,
                        call_kwargs=routed_kwargs,
                        started_at=log_started_at,
                        ended_at=chat_logs.utc_now_iso(),
                        error=error,
                        attempt=step_number,
                    )
                # Codex reports a reply stopped at its output limit as an error.
                if not isinstance(error, OpenAICodexError) or not is_retryable_model_output_error(error):
                    if last_cut_off is None or not isinstance(error, Exception):
                        raise
                    # A resend failed (or the note made it too large for the context):
                    # hand back the earlier cut-off, never an error the first send did
                    # not have. Cancellation still propagates.
                    return await self._hand_back_output_cut_off(
                        last_cut_off,
                        role_id=role_id,
                        task_id=task_id,
                        stopped_by=(
                            "context" if isinstance(error, ProviderContextLengthError)
                            else type(error).__name__
                        ),
                    )
                truncation = error
            if log_scope is not None and response is not None:
                # Saved before unfinished thinking is dropped: the record keeps it.
                await chat_logs.chat_log_recorder.record_model_call(
                    scope=log_scope,
                    role_id=role_id,
                    task_id=task_id,
                    call_kwargs=routed_kwargs,
                    started_at=log_started_at,
                    ended_at=chat_logs.utc_now_iso(),
                    response=response,
                    attempt=step_number,
                )
            if response is not None:
                response.pop(chat_logs.RAW_REASONING_KEY, None)
            if truncation is None:
                drop_unfinished_thinking(response, context=task_id)
                if not self._reply_cut_off_before_answer(response):
                    await self._consume_boost_next_for_reply(response, boost_mode, consume_boost_count)
                    return response

            if step_number:
                note_asks += 1
            cut_off = self._output_cut_off_route(role_id, response, steps)
            lower = None
            if override is None and cut_off["auto"]:
                lower = await next_lower_effort(
                    cut_off["provider"], cut_off["model"], cut_off["requested"]
                )
            if lower is None:
                sent = await sent_reasoning_effort(
                    cut_off["provider"], cut_off["model"], cut_off["requested"]
                )
                last_cut_off = progress["last_cut_off"] = {
                    "cut_off": cut_off, "sent": sent, "response": response, "truncation": truncation,
                    "override": override is not None, "note_asks": note_asks,
                    "boost_mode": boost_mode, "consume_boost_count": consume_boost_count,
                    "sent_messages": routed_kwargs.get("messages"),
                }
                if note_retry_limit is None or note_retries < note_retry_limit:
                    # Nothing to lower: resend the same request with the note only.
                    note_retries += 1
                    step_number += 1
                    await self._announce_output_cut_off_retry(
                        role_id=role_id,
                        task_id=task_id,
                        cut_off=cut_off,
                        from_effort=sent,
                        to_effort=None,
                        note_retry=note_retries,
                        note_retry_limit=note_retry_limit,
                        caller_override=override is not None,
                        step_number=step_number,
                        correlation_id=correlation_id,
                    )
                    continue
                # The cut-off reply (or Codex error) still goes back as this call's answer.
                return await self._hand_back_output_cut_off(
                    last_cut_off, role_id=role_id, task_id=task_id
                )

            from_effort, lower_request, lower_sent = lower
            last_cut_off = progress["last_cut_off"] = {
                "cut_off": cut_off, "sent": from_effort, "response": response, "truncation": truncation,
                "override": False, "note_asks": note_asks,
                "boost_mode": boost_mode, "consume_boost_count": consume_boost_count,
                "sent_messages": routed_kwargs.get("messages"),
            }
            # A parallel call of this role may already have stepped lower; never go back up.
            remembered = self._remembered_auto_effort_steps(role_id).get(cut_off["scope"])
            if remembered:
                remembered_sent = await sent_reasoning_effort(
                    cut_off["provider"], cut_off["model"], remembered
                )
                if 0 <= effort_rank(remembered_sent) < effort_rank(lower_sent):
                    lower_request, lower_sent = remembered, str(remembered_sent)
            steps[cut_off["scope"]] = lower_request
            self._remember_auto_effort_step(
                role_id, cut_off["scope"], model=cut_off["model"], effort=lower_request
            )
            step_number += 1
            await self._announce_output_cut_off_retry(
                role_id=role_id,
                task_id=task_id,
                cut_off=cut_off,
                from_effort=from_effort,
                to_effort=lower_sent,
                note_retry=0,
                note_retry_limit=note_retry_limit,
                caller_override=False,
                step_number=step_number,
                correlation_id=correlation_id,
            )

    async def _hand_back_output_cut_off(
        self,
        last: Dict[str, Any],
        *,
        role_id: str,
        task_id: str,
        stopped_by: str = "",
    ) -> Dict[str, Any]:
        """Report a cut-off reply that is not resent again, then return it (or raise Codex's error).

        ``stopped_by`` names what ended the resends early: ``context`` (the noted
        request no longer fit), ``max_call_time``, or a failed resend's error type.
        """
        await self._report_output_cut_off(
            role_id=role_id,
            task_id=task_id,
            cut_off=last["cut_off"],
            sent_effort=last["sent"],
            caller_override=last["override"],
            stepped_down=bool(last["note_asks"]) or bool(stopped_by),
            note_retries=last["note_asks"],
            stopped_by=stopped_by,
        )
        if last["truncation"] is not None:
            raise last["truncation"]
        await self._consume_boost_next_for_reply(
            last["response"], last["boost_mode"], last["consume_boost_count"]
        )
        return last["response"]

    async def _consume_boost_next_for_reply(
        self,
        response: Optional[Dict[str, Any]],
        boost_mode: str,
        consume_boost_count: bool,
    ) -> None:
        """Use one Boost Next count when the reply going back came from the Boost route."""
        if (
            consume_boost_count
            and boost_mode == "next_count"
            and self.extract_call_metadata(response).get("boosted")
        ):
            await boost_manager.consume_boost_count()

    def _output_cut_off_route(
        self,
        role_id: str,
        response: Optional[Dict[str, Any]],
        steps: Dict[str, str],
    ) -> Dict[str, Any]:
        """Describe the route whose reply ran out of output, from its call metadata.

        A Codex truncation arrives as an error with no reply, so its route is the
        role's own configured one.
        """
        role_config = self._role_model_configs.get(role_id)
        metadata = self.extract_call_metadata(response)
        boost_config = boost_manager.boost_config
        if response is None:
            scope = "role"
            provider = str(role_config.provider if role_config else "")
            model = _configured_role_model(role_config) if role_config else ""
            requested = self._call_reasoning_effort(
                role_config.openrouter_reasoning_effort if role_config else None,
                override=None,
                auto_step=steps.get("role"),
            )
        else:
            # A reply without call metadata names no route, so it is never stepped down.
            scope = "boost" if metadata.get("boosted") else "role"
            provider = str(metadata.get("effective_provider") or "")
            model = str(metadata.get("effective_model") or response.get("model") or "")
            requested = metadata.get("openrouter_reasoning_effort")
        configured_effort = (
            (boost_config.boost_reasoning_effort if boost_config else None)
            if scope == "boost"
            else (role_config.openrouter_reasoning_effort if role_config else None)
        )
        usage = response.get("usage") if isinstance(response, dict) else None
        output_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        return {
            "scope": scope,
            "provider": provider,
            "model": model,
            "requested": requested,
            "auto": is_auto_effort(configured_effort),
            "has_reply": response is not None,
            "output_tokens": (
                output_tokens
                if isinstance(output_tokens, int) and not isinstance(output_tokens, bool) and output_tokens > 0
                else None
            ),
        }

    @staticmethod
    def _output_cut_off_summary(cut_off: Dict[str, Any], effort: Optional[str]) -> str:
        """One sentence saying how a reply ran out of output."""
        model = cut_off["model"] or "The model"
        tokens = cut_off["output_tokens"]
        limit = f"its output limit ({tokens:,} tokens)" if tokens else "its output limit"
        at_effort = f" at reasoning effort {effort}" if effort else ""
        if cut_off["has_reply"] and effort:
            return f"{model} reached {limit} while still thinking{at_effort} and wrote no answer."
        if cut_off["has_reply"]:
            return f"{model} reached {limit} before writing any answer."
        return f"{model} reached {limit}{at_effort} before it finished its reply."

    @classmethod
    def _with_output_cut_off_note(cls, messages: Any) -> List[Dict[str, Any]]:
        """The request's messages with the answer-sooner note after its last turn.

        A last user turn with text content gets the note appended; anything else
        (a tool result, structured content) is followed by a new user turn. The
        caller's messages are never changed, and the note is never stacked.
        """
        noted = list(messages or [])
        last = noted[-1] if noted else None
        if isinstance(last, dict) and last.get("role") == "user" and isinstance(last.get("content"), str):
            noted[-1] = {**last, "content": f"{last['content']}\n\n{cls.OUTPUT_CUT_OFF_RETRY_NOTE}"}
        else:
            noted.append({"role": "user", "content": cls.OUTPUT_CUT_OFF_RETRY_NOTE})
        return noted

    async def _announce_output_cut_off_retry(
        self,
        *,
        role_id: str,
        task_id: str,
        cut_off: Dict[str, Any],
        from_effort: Optional[str],
        to_effort: Optional[str],
        note_retry: int,
        note_retry_limit: Optional[int],
        caller_override: bool,
        step_number: int,
        correlation_id: str,
    ) -> None:
        """Publish the error and the resend as one retry item, then resend at once.

        ``to_effort`` names an Auto step-down; without one the same effort is resent
        with only the answer-sooner note (``note_retry`` of the allowed resends).
        """
        summary = self._output_cut_off_summary(cut_off, from_effort)
        logger.warning(
            "Reply for role '%s' task '%s' ran out of output at reasoning effort %s; "
            "resending %s with the answer-sooner note.",
            redact_log_text(role_id, 160),
            redact_log_text(task_id, 120),
            from_effort or "none",
            f"at {to_effort}" if to_effort else f"unchanged (note retry {note_retry})",
        )
        if to_effort:
            message = (
                f"{summary} Auto reasoning effort is stepping down from {from_effort} to "
                f"{to_effort} and sending the request again, asking the model to reach its "
                f"answer sooner. This role stays at {to_effort} until its settings change or "
                "MOTO restarts."
            )
        else:
            if caller_override or not from_effort:
                why = ""
            elif cut_off["auto"]:
                why = "Auto reasoning effort has no lower level left. "
            else:
                setting = "Boost's" if cut_off["scope"] == "boost" else "This role's"
                why = f"{setting} reasoning effort is set to a fixed level, so MOTO did not lower it. "
            of_limit = f" of {note_retry_limit}" if note_retry_limit is not None else ""
            message = (
                f"{summary} {why}MOTO is sending the request again, asking the model to reach "
                f"its answer sooner (extra try {note_retry}{of_limit})."
            )
        await self.emit_and_wait_for_retry(
            {
                "provider": cut_off["provider"],
                "provider_label": provider_display_label(cut_off["provider"]),
                "role_id": role_id,
                "model": cut_off["model"],
                "task_id": task_id,
                "route_kind": "boost" if cut_off["scope"] == "boost" else "primary",
                "retry_attempt": step_number,
                "correlation_id": correlation_id,
                "retry_after_seconds": 0,
                "retry_layer": "router",
                "reason": "reasoning_output_exhausted",
                "error_summary": summary,
                "message": message,
            },
            role_id=role_id,
        )

    async def _report_output_cut_off(
        self,
        *,
        role_id: str,
        task_id: str,
        cut_off: Dict[str, Any],
        sent_effort: Optional[str],
        caller_override: bool,
        stepped_down: bool,
        note_retries: int = 0,
        stopped_by: str = "",
    ) -> None:
        """Publish one operational item for a cut-off reply that is not resent again.

        The reply (or Codex error) still goes back to the caller unchanged, so each
        workflow keeps its own handling. Publication failure never fails the call.
        """
        summary = self._output_cut_off_summary(cut_off, sent_effort)
        if note_retries:
            times = "once" if note_retries == 1 else f"{note_retries} times"
            summary = (
                f"{summary} MOTO asked it {times} to reach its answer sooner, and the "
                "reply goes back to the workflow."
            )
        if stopped_by:
            if stopped_by == "context":
                why = "Sending it again with a note to answer sooner no longer fit the context window."
            elif stopped_by == "max_call_time":
                why = "This role's Max call time stopped the request MOTO sent again."
            else:
                why = f"The request MOTO sent again failed ({stopped_by})."
            advice = (
                f"{why} Raise this role's Max Output Tokens, or use a model that needs less thinking."
            )
        elif caller_override or not sent_effort:
            advice = "Raise this role's Max Output Tokens, or use a model that needs less thinking."
        elif cut_off["auto"]:
            advice = (
                "Auto reasoning effort has no lower level to step down to. Raise this role's "
                "Max Output Tokens, or use a model that needs less thinking."
            )
        else:
            setting = "Boost's" if cut_off["scope"] == "boost" else "This role's"
            advice = (
                f"{setting} reasoning effort is set to a fixed level, so MOTO did not lower it. "
                "Choose a lower effort or Auto, or raise Max Output Tokens."
            )
        logger.warning(
            "Reply for role '%s' task '%s' ran out of output before any answer "
            "(effort %s, stepped down: %s).",
            redact_log_text(role_id, 160),
            redact_log_text(task_id, 120),
            sent_effort or "none",
            stepped_down,
        )
        try:
            fields = self.route_identity_for_role(
                role_id,
                model=cut_off["model"],
                provider=cut_off["provider"],
                route_kind="boost" if cut_off["scope"] == "boost" else "",
                task_id=task_id,
            )
            payload: Dict[str, Any] = {
                "event_id": f"{MODEL_OUTPUT_CONTRACT_FAILED_EVENT}:{uuid.uuid4().hex}",
                "role_id": role_id,
                "task_id": task_id,
                "workflow_mode": str(fields.get("workflow_mode") or ""),
                "contract_stage": "output_limit",
                "error_summary": summary,
                "message": with_route_identity(f"{summary} {advice}", fields),
                "activity_classification": "operational",
                "activity_category": "model_output",
                "activity_severity": "warning",
                "activity_outcome": "output_limit_reached",
                **self._role_activity_source_fields(role_id),
            }
            payload = merge_route_identity(payload, fields)
            await self._broadcast(
                MODEL_OUTPUT_CONTRACT_FAILED_EVENT,
                normalize_activity_payload(MODEL_OUTPUT_CONTRACT_FAILED_EVENT, payload),
            )
        except Exception as exc:  # visibility must never fail the role's work
            logger.warning(
                "Could not publish output-limit activity for role '%s': %s",
                redact_log_text(role_id, 160),
                type(exc).__name__,
            )

    async def _generate_completion_once_routed(
        self,
        task_id: str,
        role_id: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature_variant: int = 0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Execute one routed call; the public helper adds safe route context."""
        forced_boost_mode = kwargs.pop("_moto_force_boost_mode", None)
        strict_boost = kwargs.pop("_moto_strict_boost", False)
        reasoning_effort_override = kwargs.pop("_moto_reasoning_effort_override", None)
        # Lower efforts chosen for this call's Auto routes: {"role" | "boost": effort}.
        auto_effort_steps = kwargs.pop("_moto_auto_effort_steps", None) or {}
        workflow_mode_hint = kwargs.pop("_moto_assistant_workflow_mode", None)
        # True while the caller can still shrink this prompt (drop its oldest
        # feedback or an optional block): a context rejection then goes back to
        # the caller, and the local fallback is kept for its smallest prompt.
        context_shed_pending = bool(kwargs.pop("_moto_context_shed_pending", False))
        requested_model = model
        async with self._state_lock:
            initial_role_config = self._role_model_configs.get(role_id)
        configured_provider = initial_role_config.provider if initial_role_config else None
        role_reasoning_effort = self._call_reasoning_effort(
            initial_role_config.openrouter_reasoning_effort if initial_role_config else None,
            override=reasoning_effort_override,
            auto_step=auto_effort_steps.get("role"),
        )
        temperature = (
            await self._resolve_call_temperature(
                provider=initial_role_config.provider,
                model=_configured_role_model(initial_role_config),
                role_temperature=initial_role_config.temperature,
                variant=temperature_variant,
            )
            if initial_role_config
            else None
        )

        # Check if task should use boost (unified check for all boost modes)
        if forced_boost_mode == "__none__":
            boost_mode = None
        elif forced_boost_mode is not None:
            boost_mode = forced_boost_mode
        else:
            boost_mode = self._determine_boost_mode(task_id)
        
        if boost_mode and boost_manager.boost_config:
            boost_model = boost_manager.boost_config.boost_model_id
            boost_provider = boost_manager.boost_config.boost_provider
            provider_info = f" via {boost_provider}" if boost_provider else " (auto-routing)"
            logger.info(f"Task {task_id} using boost ({boost_mode}): {boost_model}{provider_info}")
            
            # Get prompt preview for logging
            prompt_preview = ""
            if messages:
                last_message = self._prompt_for_logging(messages)
                prompt_preview = last_message or ""
            
            start_time = time.time()
            
            try:
                boost_api_key = (
                    boost_manager.boost_config.openrouter_api_key or
                    rag_config.openrouter_api_key
                )
                if not boost_api_key:
                    raise RuntimeError("Boost requested but no OpenRouter API key is available")

                # Create temporary client with boost API key
                boost_client = OpenRouterClient(boost_api_key)
                boost_provider = boost_manager.boost_config.boost_provider
                boost_reasoning_effort = self._call_reasoning_effort(
                    boost_manager.boost_config.boost_reasoning_effort,
                    override=reasoning_effort_override,
                    auto_step=auto_effort_steps.get("boost"),
                )
                try:
                    boost_temperature = await self._resolve_call_temperature(
                        provider="openrouter",
                        model=boost_model,
                        role_temperature=boost_manager.boost_config.boost_temperature,
                        variant=temperature_variant,
                        openrouter_api_key=boost_api_key,
                    )
                    result = await self._with_hung_connection_watchdog(
                        boost_client.generate_completion(
                            model=boost_model,
                            messages=messages,
                            temperature=boost_temperature,
                            max_tokens=self._effective_max_tokens(
                                max_tokens,
                                boost_manager.boost_config.boost_max_output_tokens,
                                role_id,
                            ),
                            response_format=response_format,
                            provider=boost_provider,
                            reasoning_effort=boost_reasoning_effort,
                            tools=tools,
                            tool_choice=tool_choice,
                            cache_scope=await self._prompt_cache_scope(role_id, workflow_mode_hint),
                            retry_callback=self._provider_retry_callback(
                                role_id,
                                route_kind="boost",
                                task_id=task_id,
                                configured_model=(
                                    _configured_role_model(initial_role_config)
                                    if initial_role_config
                                    else requested_model
                                ),
                                configured_provider=configured_provider or "",
                                configured_host_provider=boost_provider or "",
                            ),
                        ),
                        role_id=role_id,
                        model=boost_model,
                        provider=boost_provider or "OpenRouter",
                        provider_id="openrouter",
                        route_kind="boost",
                        task_id=task_id,
                        configured_host_provider=boost_provider or "",
                    )
                    
                    # Calculate duration
                    duration_ms = (time.time() - start_time) * 1000
                    
                    # Check for missing choices (upstream provider timeout/error)
                    if not result.get("choices"):
                        logger.error(
                            "OpenRouter boost response missing 'choices' after %.0fms - %s",
                            duration_ms,
                            _response_shape_for_logging(result),
                        )
                        
                        # Log as failure
                        await boost_logger.log_boost_call(
                            task_id=task_id,
                            role_id=role_id,
                            model=boost_model,
                            prompt_preview=prompt_preview,
                            response_content="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            boost_mode=boost_mode,
                            error="Response missing 'choices' - upstream provider timeout or error"
                        )
                        
                        # Raise so retry/fallback logic can handle it
                        raise ValueError(f"OpenRouter response missing 'choices' after {duration_ms:.0f}ms (upstream provider timeout)")
                    
                    # Extract response content for logging
                    response_content = ""
                    tokens_used = None
                    
                    if result.get("choices"):
                        response_content = extract_response_text(result, context=task_id)
                    if result.get("usage"):
                        tokens_used = result["usage"].get("total_tokens")
                        _pt = result["usage"].get("prompt_tokens")
                        _ct = result["usage"].get("completion_tokens")
                        if _pt is not None and _ct is not None:
                            token_tracker.track(boost_model, _pt, _ct)
                            await self._broadcast("token_usage_updated", token_tracker.get_stats())

                    result = self._annotate_response_with_call_metadata(
                        result,
                        task_id=task_id,
                        role_id=role_id,
                        configured_model=requested_model,
                        actual_model=boost_model,
                        configured_provider=configured_provider,
                        actual_provider="openrouter",
                        boosted=True,
                        boost_mode=boost_mode,
                        openrouter_provider=boost_provider,
                        openrouter_reasoning_effort=boost_reasoning_effort,
                    )
                    
                    # Log the boost call
                    await boost_logger.log_boost_call(
                        task_id=task_id,
                        role_id=role_id,
                        model=boost_model,
                        prompt_preview=prompt_preview,
                        response_content=response_content,
                        tokens_used=tokens_used,
                        duration_ms=duration_ms,
                        success=True,
                        boost_mode=boost_mode
                    )
                    
                    # Log to autonomous API logger if callback set
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=boost_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response=response_content,
                            tokens_used=tokens_used,
                            duration_ms=duration_ms,
                            success=True,
                            error=None,
                            phase=self._current_autonomous_phase
                        )
                    
                    # Track model usage for Tier 3
                    await self._track_model_usage(boost_model)

                    # The Boost Next count is used by the caller once the reply is final.
                    return result
                finally:
                    await boost_client.close()
                    
            except RateLimitError as e:
                # Rate limit error - log and fall through to primary (boost has no fallback concept)
                duration_ms = (time.time() - start_time) * 1000
                await boost_logger.log_boost_call(
                    task_id=task_id,
                    role_id=role_id,
                    model=boost_model,
                    prompt_preview=prompt_preview,
                    response_content="",
                    duration_ms=duration_ms,
                    success=False,
                    error=str(e),
                    boost_mode=boost_mode
                )
                
                # Log to autonomous API logger if callback set
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=boost_model,
                        provider="openrouter",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=f"Rate Limit: {str(e)}",
                        phase=self._current_autonomous_phase
                    )
                
                logger.warning(f"Boost model rate limited for task {task_id}: {e}")
                
                # Broadcast rate limit event to frontend
                await self._broadcast("openrouter_rate_limit", _merge_route_fields({
                    "model": boost_model,
                    "provider": "openrouter",
                    "role_id": role_id,
                    "message": f"OpenRouter rate limit hit for '{boost_model}' after retries exhausted."
                }, self.route_identity_for_role(
                    role_id,
                    error=e,
                    model=boost_model,
                    provider="openrouter",
                    route_kind="boost",
                    task_id=task_id,
                    configured_host_provider=boost_provider or "",
                )))
                
                # Fall through to primary model (boost has no fallback concept)
                logger.info(f"Boost rate limited, using primary model for task {task_id}")
                if strict_boost:
                    raise RuntimeError(f"Strict boost call failed for task {task_id}: {e}") from e
            
            except OpenRouterPrivacyPolicyError as e:
                # Privacy policy error - log and crash (boost has no fallback concept)
                duration_ms = (time.time() - start_time) * 1000
                await boost_logger.log_boost_call(
                    task_id=task_id,
                    role_id=role_id,
                    model=boost_model,
                    prompt_preview=prompt_preview,
                    response_content="",
                    duration_ms=duration_ms,
                    success=False,
                    error=str(e),
                    boost_mode=boost_mode
                )
                
                # Log to autonomous API logger if callback set
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=boost_model,
                        provider="openrouter",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=f"Privacy Policy Error: {str(e)}",
                        phase=self._current_autonomous_phase
                    )
                
                logger.error(f"OpenRouter privacy policy error for boost task {task_id}: {e}")
                
                # Broadcast warning to frontend
                await self._broadcast("openrouter_privacy_error", _merge_route_fields({
                    "error_type": "privacy_policy",
                    "model": boost_model,
                    "provider": "openrouter",
                    "role_id": role_id,
                    "message": "Model requires privacy policy acceptance",
                    "solution_url": "https://openrouter.ai/settings/privacy",
                    "solution_text": (
                        "To use free models on OpenRouter:\n\n"
                        "1. Visit https://openrouter.ai/settings/privacy\n"
                        "2. Enable 'Allow my data to be used for model training'\n"
                        "3. Save your settings\n\n"
                        "Free models on OpenRouter require this setting because they are "
                        "subsidized through training data collection. Alternatively, you can:\n\n"
                        "• Use a paid OpenRouter model instead\n"
                        "• Configure a local fallback model in settings"
                    )
                }, self.route_identity_for_role(
                    role_id,
                    error=e,
                    model=boost_model,
                    provider="openrouter",
                    route_kind="boost",
                    task_id=task_id,
                    configured_host_provider=boost_provider or "",
                )))

                # Raise clear error - boost mode has no fallback concept
                raise RuntimeError(
                    f"Cannot use boost: OpenRouter privacy settings are blocking free models. "
                    f"Please visit https://openrouter.ai/settings/privacy and enable "
                    f"'Allow my data to be used for model training', OR use a paid OpenRouter model."
                )
                
            except CreditExhaustionError as e:
                # Log the failed boost call
                duration_ms = (time.time() - start_time) * 1000
                await boost_logger.log_boost_call(
                    task_id=task_id,
                    role_id=role_id,
                    model=boost_model,
                    prompt_preview=prompt_preview,
                    response_content="",
                    duration_ms=duration_ms,
                    success=False,
                    error=str(e),
                    boost_mode=boost_mode
                )
                
                # Log to autonomous API logger if callback set
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=boost_model,
                        provider="openrouter",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=str(e),
                        phase=self._current_autonomous_phase
                    )
                
                # Boost credits exhausted - fall back to primary for this task
                logger.warning(f"Boost credits exhausted for task {task_id}, using primary model")
                await self._broadcast("boost_credits_exhausted", _merge_route_fields({
                    "task_id": task_id,
                    "role_id": role_id,
                    "model": boost_model,
                    "provider": "openrouter",
                    "message": "Boost credits exhausted, falling back to primary model"
                }, self.route_identity_for_role(
                    role_id,
                    error=e,
                    model=boost_model,
                    provider="openrouter",
                    route_kind="boost",
                    task_id=task_id,
                    configured_host_provider=boost_provider or "",
                )))
                if strict_boost:
                    raise RuntimeError(f"Strict boost call credits exhausted for task {task_id}: {e}") from e
                # Continue to primary model routing below
                
            except ProviderContextLengthError as e:
                duration_ms = (time.time() - start_time) * 1000
                await boost_logger.log_boost_call(
                    task_id=task_id,
                    role_id=role_id,
                    model=boost_model,
                    prompt_preview=prompt_preview,
                    response_content="",
                    duration_ms=duration_ms,
                    success=False,
                    error=e.safe_message,
                    boost_mode=boost_mode,
                )
                typed_error = _typed_provider_context_error(
                    e,
                    provider="openrouter",
                    model=boost_model,
                    route_kind="boost",
                )
                if strict_boost:
                    raise typed_error from e
                logger.warning(
                    "Boost context limit rejected task %s; trying primary route",
                    task_id,
                )
            except Exception as e:
                # Log the failed boost call
                duration_ms = (time.time() - start_time) * 1000
                await boost_logger.log_boost_call(
                    task_id=task_id,
                    role_id=role_id,
                    model=boost_model,
                    prompt_preview=prompt_preview,
                    response_content="",
                    duration_ms=duration_ms,
                    success=False,
                    error=str(e),
                    boost_mode=boost_mode
                )
                
                # Log to autonomous API logger if callback set
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=boost_model,
                        provider="openrouter",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=str(e),
                        phase=self._current_autonomous_phase
                    )
                
                logger.error(f"Boost API error for task {task_id}: {e}, using primary model")
                if strict_boost:
                    raise RuntimeError(f"Strict boost call failed for task {task_id}: {e}") from e
                # Fall through to primary model
        
        # Check role fallback state
        async with self._state_lock:
            role_config = self._role_model_configs.get(role_id)
            if role_config is None:
                raise ProviderRepairRequiredError(
                    provider="unconfigured",
                    provider_label="Model routing",
                    role_id=role_id,
                    model=model,
                    reason="role_not_configured",
                    message=(
                        f"Model role '{role_id}' is not configured. "
                        "MOTO refused to guess a provider route."
                    ),
                    terminal_guidance=(
                        "Configure this role with explicit provider, model, context-window, "
                        "and max-output settings before retrying the workflow."
                    ),
                    task_id=task_id,
                )
            fallback_state = self._role_fallback_state.get(role_id, role_config.provider)

            if system_config.generic_mode and role_config and fallback_state != "openrouter":
                logger.warning(
                    "Generic mode reset role '%s' fallback state from %s to OpenRouter.",
                    role_id,
                    fallback_state,
                )
                fallback_state = "openrouter"
                self._role_fallback_state[role_id] = "openrouter"
            elif (
                role_config
                and role_config.provider in CLOUD_PROVIDER_IDS
                and fallback_state == "lm_studio"
                and role_id in self._oauth_cooldown_fallback_roles
                and not self.is_provider_cooling_down(role_config.provider)
            ):
                logger.info(
                    "%s cooldown expired for role '%s'; returning role to its configured provider.",
                    role_config.provider,
                    role_id,
                )
                fallback_state = role_config.provider
                self._role_fallback_state[role_id] = role_config.provider
                self._oauth_cooldown_fallback_roles.discard(role_id)
        
        # If OpenRouter configured and not fallen back, try OpenRouter
        if fallback_state == "openrouter" and role_config:
            # Lazy-initialize OpenRouter client if needed
            if not self._openrouter_client:
                # Check if API key is available in rag_config
                from backend.shared.config import rag_config
                if rag_config.openrouter_api_key:
                    logger.info(f"Lazy-initializing OpenRouter client for role {role_id}")
                    self.set_openrouter_api_key(rag_config.openrouter_api_key)
                elif not role_config.lm_studio_fallback_id:
                    # No API key AND no fallback - cannot proceed
                    error_msg = (
                        f"Role '{role_id}' is configured for OpenRouter but no API key is set "
                        f"and no local fallback is configured. Please set OpenRouter API key "
                        f"or configure a local fallback model."
                    )
                    logger.error(error_msg)
                    raise ProviderRepairRequiredError(
                        provider="openrouter",
                        provider_label="OpenRouter",
                        role_id=role_id,
                        model=role_config.openrouter_model_id or role_config.model_id,
                        reason="missing_api_key",
                        message=error_msg,
                        terminal_guidance=(
                            "Set a valid OpenRouter API key, change this role's provider, "
                            "or configure a local fallback."
                        ),
                        configured_provider=role_config.provider,
                        configured_model=role_config.openrouter_model_id or role_config.model_id,
                        configured_host_provider=role_config.openrouter_provider or "",
                        effective_host_provider=role_config.openrouter_provider or "",
                        route_kind="primary",
                        task_id=task_id,
                    )
                else:
                    # No API key but fallback exists - use fallback
                    logger.warning(f"Role '{role_id}' configured for OpenRouter but no API key set. Using local fallback: {role_config.lm_studio_fallback_id}")
                    model = role_config.lm_studio_fallback_id
                    # Skip OpenRouter block entirely, go to LM Studio
            
            if self._openrouter_client:
                openrouter_model = role_config.openrouter_model_id or role_config.model_id
                openrouter_provider = role_config.openrouter_provider
                
                # Account-wide free credit exhaustion pre-check
                is_free = is_openrouter_free_model(openrouter_model)
                if is_free and free_model_manager.is_account_exhausted():
                    if role_config.lm_studio_fallback_id:
                        logger.warning(
                            f"Account free credits exhausted. Using local fallback for role '{role_id}': "
                            f"{role_config.lm_studio_fallback_id}"
                        )
                        model = role_config.lm_studio_fallback_id
                    else:
                        await self._broadcast("account_credits_exhausted", _merge_route_fields({
                            "role_id": role_id,
                            "model": openrouter_model,
                            "provider": "openrouter",
                            "message": "OpenRouter account free credits depleted. Add credits at openrouter.ai or configure a local fallback."
                        }, self.route_identity_for_role(
                            role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            route_kind="primary",
                            task_id=task_id,
                            configured_host_provider=openrouter_provider or "",
                        )))
                        raise FreeModelExhaustedError(
                            f"Account free credits exhausted and no local fallback for role '{role_id}'.",
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            route_kind="primary",
                            task_id=task_id,
                            configured_host_provider=openrouter_provider or "",
                        )
                
                provider_info = f" via {openrouter_provider}" if openrouter_provider else ""
                # The daily free-tier window blocks every free route until its
                # reset, so no request is sent while it is active.
                free_tier_resets_at = (
                    openrouter_free_tier_resets_at() if is_free else None
                )

                start_time = time.time()

                try:
                    if free_tier_resets_at is not None:
                        raise OpenRouterUsageLimitError(
                            model=openrouter_model,
                            resets_at=free_tier_resets_at,
                        )
                    logger.debug(f"Role {role_id} using OpenRouter: {openrouter_model}{provider_info}")
                    result = await self._with_hung_connection_watchdog(
                        self._openrouter_client.generate_completion(
                            model=openrouter_model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                            response_format=response_format,
                            provider=openrouter_provider,
                            reasoning_effort=role_reasoning_effort,
                            tools=tools,
                            tool_choice=tool_choice,
                            allow_provider_auto_fallback=role_id.endswith("_assistant"),
                            cache_scope=await self._prompt_cache_scope(role_id, workflow_mode_hint),
                            retry_callback=self._provider_retry_callback(
                                role_id,
                                task_id=task_id,
                                configured_model=openrouter_model,
                                configured_provider=role_config.provider,
                                configured_host_provider=openrouter_provider or "",
                            ),
                        ),
                        role_id=role_id,
                        model=openrouter_model,
                        provider=openrouter_provider or "OpenRouter",
                        provider_id="openrouter",
                        route_kind="primary",
                        task_id=task_id,
                        configured_host_provider=openrouter_provider or "",
                    )
                    
                    # Calculate duration and extract response
                    duration_ms = (time.time() - start_time) * 1000
                    provider_auto_fallback = None
                    if isinstance(result, dict):
                        provider_auto_fallback = result.pop("_moto_openrouter_provider_auto_fallback", None)
                    if provider_auto_fallback and openrouter_provider:
                        logger.warning(
                            "Clearing unavailable OpenRouter host provider '%s' for Assistant role '%s'; future calls will use Auto routing.",
                            redact_log_text(openrouter_provider, 120),
                            role_id,
                        )
                        role_config.openrouter_provider = None
                        openrouter_provider = None
                    
                    # Check for missing choices (upstream provider timeout/error)
                    if not result.get("choices"):
                        logger.error(
                            "OpenRouter response missing 'choices' after %.0fms - %s",
                            duration_ms,
                            _response_shape_for_logging(result),
                        )
                        raise ValueError(f"OpenRouter response missing 'choices' after {duration_ms:.0f}ms (upstream provider timeout)")
                    
                    response_content = ""
                    tokens_used = None
                    if result.get("choices"):
                        response_content = extract_response_text(result, context=task_id)
                    if result.get("usage"):
                        tokens_used = result["usage"].get("total_tokens")
                        _pt = result["usage"].get("prompt_tokens")
                        _ct = result["usage"].get("completion_tokens")
                        if _pt is not None and _ct is not None:
                            token_tracker.track(openrouter_model, _pt, _ct)
                            await self._broadcast("token_usage_updated", token_tracker.get_stats())

                    result = self._annotate_response_with_call_metadata(
                        result,
                        task_id=task_id,
                        role_id=role_id,
                        configured_model=requested_model,
                        actual_model=openrouter_model,
                        configured_provider=role_config.provider if role_config else configured_provider or "openrouter",
                        actual_provider="openrouter",
                        boosted=False,
                        boost_mode=None,
                        openrouter_provider=openrouter_provider,
                        openrouter_reasoning_effort=role_reasoning_effort,
                    )
                    
                    # Log to autonomous API logger if callback set
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response=response_content,
                            tokens_used=tokens_used,
                            duration_ms=duration_ms,
                            success=True,
                            error=None,
                            phase=self._current_autonomous_phase
                        )
                    
                    # Track model usage for Tier 3
                    await self._track_model_usage(openrouter_model)
                    self._clear_retryable_provider_backoff("openrouter", role_id, openrouter_model)
                    if is_free:
                        await self._confirm_openrouter_free_tier_resumed(
                            role_id=role_id,
                            model=openrouter_model,
                            task_id=task_id,
                        )

                    return result

                except OpenRouterUsageLimitError as e:
                    # Account-wide daily free-model limit: one provider cooldown
                    # until the reported reset; rotation would hit the same limit.
                    if free_tier_resets_at is None and self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=(time.time() - start_time) * 1000,
                            success=False,
                            error=f"Usage Limit: {str(e)}",
                            phase=self._current_autonomous_phase
                        )
                    model = await self._route_openrouter_free_tier_limit(
                        e,
                        role_id=role_id,
                        model=openrouter_model,
                        fallback_model=role_config.lm_studio_fallback_id or "",
                        task_id=task_id,
                        configured_host_provider=openrouter_provider or "",
                    )

                except RateLimitError as e:
                    # Rate limit error - attempt free model rotation chain before fallback
                    duration_ms = (time.time() - start_time) * 1000
                    
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=f"Rate Limit: {str(e)}",
                            phase=self._current_autonomous_phase
                        )
                    
                    logger.warning(f"OpenRouter rate limit for role {role_id}: {e}")
                    
                    await self._broadcast("openrouter_rate_limit", _merge_route_fields({
                        "model": openrouter_model,
                        "provider": "openrouter",
                        "role_id": role_id,
                        "message": f"OpenRouter rate limit hit for '{openrouter_model}' after retries exhausted."
                    }, self.route_identity_for_role(
                        role_id,
                        error=e,
                        model=openrouter_model,
                        provider="openrouter",
                        route_kind="primary",
                        task_id=task_id,
                        configured_host_provider=openrouter_provider or "",
                    )))
                    
                    # Mark this model as failed for rotation
                    free_model_manager.mark_model_failed(openrouter_model)
                    
                    # --- FREE MODEL ROTATION CHAIN ---
                    rotated_result = await self._try_free_model_rotation(
                        task_id=task_id,
                        role_id=role_id,
                        original_model=openrouter_model,
                        configured_model=requested_model,
                        configured_provider=role_config.provider if role_config else configured_provider or "openrouter",
                        messages=messages,
                        role_temperature=role_config.temperature,
                        temperature_variant=temperature_variant,
                        max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                        response_format=response_format,
                        reasoning_effort=role_reasoning_effort,
                        tools=tools,
                        tool_choice=tool_choice,
                        has_lm_studio_fallback=bool(role_config and role_config.lm_studio_fallback_id),
                        cache_scope=await self._prompt_cache_scope(role_id, workflow_mode_hint),
                    )
                    if rotated_result is not None:
                        free_model_manager.clear_failed_models()  # Success - clear failures
                        return rotated_result

                    rotation_free_tier_resets_at = openrouter_free_tier_resets_at()
                    if rotation_free_tier_resets_at is not None:
                        # A rotated route hit the daily free-tier limit: raises the
                        # typed cooldown without a fallback, else uses the fallback.
                        await self._route_openrouter_free_tier_limit(
                            OpenRouterUsageLimitError(
                                model=openrouter_model,
                                resets_at=rotation_free_tier_resets_at,
                            ),
                            role_id=role_id,
                            model=openrouter_model,
                            fallback_model=role_config.lm_studio_fallback_id or "",
                            task_id=task_id,
                            configured_host_provider=openrouter_provider or "",
                        )

                    # Rotation chain exhausted — try local fallback
                    if not role_config.lm_studio_fallback_id:
                        rotation_ran = (
                            free_model_manager.looping_enabled
                            or free_model_manager.auto_selector_enabled
                        )
                        raise FreeModelExhaustedError(
                            f"All free model options exhausted for role '{role_id}'. "
                            f"No local fallback configured.",
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            route_kind=(
                                ("free_rotation" if free_model_manager.looping_enabled else "auto_selector")
                                if rotation_ran
                                else "primary"
                            ),
                            task_id=task_id,
                            configured_host_provider=(
                                "" if rotation_ran else openrouter_provider or ""
                            ),
                        )
                    
                    fallback_model = role_config.lm_studio_fallback_id
                    logger.info(
                        f"Free model rotation exhausted for role '{role_id}'. "
                        f"Temporarily using local fallback: {fallback_model}"
                    )
                    model = fallback_model
                
                except OpenRouterPrivacyPolicyError as e:
                    # Privacy policy error - try local fallback if configured
                    duration_ms = (time.time() - start_time) * 1000
                    
                    # Log to autonomous API logger if callback set
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=f"Privacy Policy Error: {str(e)}",
                            phase=self._current_autonomous_phase
                        )
                    
                    logger.error(f"OpenRouter privacy policy error for role {role_id}: {e}")
                    
                    # Broadcast warning to frontend
                    await self._broadcast("openrouter_privacy_error", _merge_route_fields({
                        "error_type": "privacy_policy",
                        "model": openrouter_model,
                        "provider": "openrouter",
                        "role_id": role_id,
                        "message": "Model requires privacy policy acceptance",
                        "solution_url": "https://openrouter.ai/settings/privacy",
                        "solution_text": (
                            "To use free models on OpenRouter:\n\n"
                            "1. Visit https://openrouter.ai/settings/privacy\n"
                            "2. Enable 'Allow my data to be used for model training'\n"
                            "3. Save your settings\n\n"
                            "Free models on OpenRouter require this setting because they are "
                            "subsidized through training data collection. Alternatively, you can:\n\n"
                            "• Use a paid OpenRouter model instead\n"
                            "• Configure a local fallback model in settings"
                        )
                    }, self.route_identity_for_role(
                        role_id,
                        error=e,
                        model=openrouter_model,
                        provider="openrouter",
                        route_kind="primary",
                        task_id=task_id,
                        configured_host_provider=openrouter_provider or "",
                    )))
                    
                    # CHECK: Is fallback configured?
                    if not role_config.lm_studio_fallback_id:
                        # NO FALLBACK - raise clear error
                        error_msg = (
                            f"OpenRouter privacy settings are blocking free models for role '{role_id}' "
                            f"and no local fallback configured. "
                            f"Please visit https://openrouter.ai/settings/privacy and enable "
                            f"'Allow my data to be used for model training', OR configure an LM Studio "
                            f"fallback model in settings."
                        )
                        logger.error(error_msg)
                        raise ProviderRepairRequiredError(
                            provider="openrouter",
                            provider_label="OpenRouter",
                            role_id=role_id,
                            model=openrouter_model,
                            reason="privacy_policy_required",
                            message=error_msg,
                            terminal_guidance=(
                                "Update OpenRouter privacy settings, select another provider, "
                                "or configure a local fallback."
                            ),
                            configured_provider=role_config.provider,
                            configured_model=openrouter_model,
                            configured_host_provider=openrouter_provider or "",
                            effective_host_provider=openrouter_provider or "",
                            route_kind="primary",
                            task_id=task_id,
                        ) from e
                    
                    # Fallback IS configured - use it
                    fallback_model = role_config.lm_studio_fallback_id
                    
                    logger.warning(
                        f"OpenRouter privacy policy blocking free models for role '{role_id}'. "
                        f"Falling back to LM Studio model: {fallback_model}"
                    )
                    
                    # Fall through to LM Studio (don't re-raise)
                    model = fallback_model
                
                except CreditExhaustionError as e:
                    # PERMANENT FALLBACK - OpenRouter credits exhausted for this role
                    duration_ms = (time.time() - start_time) * 1000
                    
                    # Log to autonomous API logger if callback set
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=f"Credit Exhaustion: {str(e)}",
                            phase=self._current_autonomous_phase
                        )
                    
                    # CHECK: Is fallback configured?
                    if not role_config.lm_studio_fallback_id:
                        # NO FALLBACK - raise clear error
                        error_msg = (
                            f"OpenRouter credits exhausted for role '{role_id}' "
                            f"and no local fallback configured. "
                            f"Please add credits to OpenRouter or configure an LM Studio "
                            f"fallback model in settings."
                        )
                        logger.error(error_msg)
                        if role_id not in self._fallback_failed_notified:
                            self._fallback_failed_notified.add(role_id)
                            await self._broadcast("openrouter_fallback_failed", _merge_route_fields({
                                "role_id": role_id,
                                "model": openrouter_model,
                                "provider": "openrouter",
                                "reason": "no_fallback_configured",
                                "message": error_msg
                            }, self.route_identity_for_role(
                                role_id,
                                error=e,
                                model=openrouter_model,
                                provider="openrouter",
                                route_kind="primary",
                                task_id=task_id,
                                configured_host_provider=openrouter_provider or "",
                            )))
                        raise ProviderRepairRequiredError(
                            provider="openrouter",
                            provider_label="OpenRouter",
                            role_id=role_id,
                            model=openrouter_model,
                            reason="credit_exhaustion",
                            message=error_msg,
                            terminal_guidance=(
                                "Add OpenRouter credits, select another provider, "
                                "or configure a local fallback."
                            ),
                            configured_provider=role_config.provider,
                            configured_model=openrouter_model,
                            configured_host_provider=openrouter_provider or "",
                            effective_host_provider=openrouter_provider or "",
                            route_kind="primary",
                            task_id=task_id,
                        ) from e
                    
                    # Fallback IS configured - use it
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                    
                    fallback_model = role_config.lm_studio_fallback_id
                    
                    logger.error(
                        f"OpenRouter credits exhausted for role '{role_id}'. "
                        f"Permanently falling back to LM Studio model: {fallback_model}"
                    )
                    
                    await self._broadcast("openrouter_fallback", _merge_route_fields({
                        "role_id": role_id,
                        "model": openrouter_model,
                        "provider": "openrouter",
                        "reason": "credit_exhaustion",
                        "message": "Credits exhausted, falling back to alternative model",
                        "fallback_model": _local_fallback_route(fallback_model)[2],
                        "fallback_provider": _local_fallback_route(fallback_model)[0],
                    }, self.route_identity_for_role(
                        role_id,
                        error=e,
                        model=openrouter_model,
                        provider="openrouter",
                        route_kind="primary",
                        task_id=task_id,
                        configured_host_provider=openrouter_provider or "",
                    )))
                    
                    # Fall through to LM Studio
                    model = fallback_model
                
                except Exception as e:
                    # Other OpenRouter error - fall back for this call only (don't mark as permanent)
                    duration_ms = (time.time() - start_time) * 1000
                    
                    # Log to autonomous API logger if callback set
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=openrouter_model,
                            provider="openrouter",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=str(e),
                            phase=self._current_autonomous_phase
                        )
                    
                    _raise_if_caller_sheds_context(
                        e,
                        context_shed_pending=context_shed_pending,
                        provider="openrouter",
                        model=openrouter_model,
                    )
                    # For non-credit errors, only fall back if fallback is configured
                    if role_config.lm_studio_fallback_id:
                        logger.error(
                            f"OpenRouter error for role '{role_id}': {e}, "
                            f"falling back to LM Studio model: {role_config.lm_studio_fallback_id}"
                        )
                        model = role_config.lm_studio_fallback_id
                        # Fall through to LM Studio
                    else:
                        # No fallback configured - re-raise the error
                        logger.error(
                            f"OpenRouter error for role '{role_id}': {e}, "
                            f"and no local fallback configured"
                        )
                        if is_transient_model_call_error(e):
                            raise self._as_retryable_provider_error(
                                provider="openrouter",
                                provider_label="OpenRouter",
                                role_id=role_id,
                                model=openrouter_model,
                                error=e,
                                route_kind="primary",
                                task_id=task_id,
                                configured_provider=role_config.provider,
                                configured_model=openrouter_model,
                                configured_host_provider=openrouter_provider or "",
                            ) from e
                        if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                            raise
                        if isinstance(e, ProviderRouteError):
                            raise self._as_provider_repair_error(
                                provider="openrouter",
                                provider_label="OpenRouter",
                                role_id=role_id,
                                model=openrouter_model,
                                error=e,
                            ) from e
                        raise
        
        subscription_client = get_api_key_subscription_client(fallback_state) if role_config else None
        if subscription_client is not None and role_config:
            subscription_provider = subscription_client.provider_id
            subscription_label = subscription_client.provider_label
            subscription_settings = subscription_client.settings
            subscription_model = role_config.model_id
            active_cooldown = self.get_provider_cooldown(subscription_provider)
            if active_cooldown:
                if role_config.lm_studio_fallback_id:
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                        self._oauth_cooldown_fallback_roles.add(role_id)
                    await self._broadcast_provider_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=subscription_model,
                            task_id=task_id,
                        ),
                        fallback_model=role_config.lm_studio_fallback_id,
                    )
                    logger.warning(
                        "%s cooldown active for role '%s'; using local fallback model %s until reset",
                        subscription_label,
                        role_id,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_provider_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=subscription_model,
                            task_id=task_id,
                        )
                    )
                    raise ProviderCooldownError(
                        provider=subscription_provider,
                        provider_label=subscription_label,
                        role_id=role_id,
                        model=subscription_model,
                        resets_at=active_cooldown.get("cooldown_until") or active_cooldown.get("resets_at"),
                        resets_in_seconds=active_cooldown.get("resets_in_seconds"),
                        plan_type=str(active_cooldown.get("plan_type") or ""),
                        message=str(active_cooldown.get("message") or ""),
                    )
            start_time = time.time()
            use_subscription = not (
                model == role_config.lm_studio_fallback_id
                and self._role_fallback_state.get(role_id) == "lm_studio"
            )
            if use_subscription:
              try:
                logger.debug("Role %s using %s: %s", role_id, subscription_label, subscription_model)
                subscription_cache = await self._subscription_cache_kwargs(
                    subscription_client, role_id, workflow_mode_hint
                )
                result = await self._with_hung_connection_watchdog(
                    subscription_client.generate_completion(
                        model=subscription_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                        response_format=response_format,
                        reasoning_effort=role_reasoning_effort,
                        tools=tools,
                        tool_choice=tool_choice,
                        **subscription_cache,
                        retry_callback=self._provider_retry_callback(
                            role_id,
                            task_id=task_id,
                            configured_model=subscription_model,
                            configured_provider=role_config.provider,
                        ),
                    ),
                    role_id=role_id,
                    model=subscription_model,
                    provider=subscription_label,
                    provider_id=subscription_provider,
                    route_kind="primary",
                    task_id=task_id,
                )
                duration_ms = (time.time() - start_time) * 1000
                if not result.get("choices"):
                    logger.error(
                        "%s response missing 'choices' after %.0fms - %s",
                        subscription_label,
                        duration_ms,
                        _response_shape_for_logging(result),
                    )
                    raise ValueError(f"{subscription_label} response missing 'choices' after {duration_ms:.0f}ms")

                response_content = extract_response_text(result, context=task_id)
                tokens_used = None
                if result.get("usage"):
                    tokens_used = result["usage"].get("total_tokens")
                    _pt = result["usage"].get("prompt_tokens")
                    _ct = result["usage"].get("completion_tokens")
                    if _pt is not None and _ct is not None:
                        token_tracker.track(subscription_model, _pt, _ct)
                        await self._broadcast("token_usage_updated", token_tracker.get_stats())

                result = self._annotate_response_with_call_metadata(
                    result,
                    task_id=task_id,
                    role_id=role_id,
                    configured_model=requested_model,
                    actual_model=subscription_model,
                    configured_provider=role_config.provider,
                    actual_provider=subscription_provider,
                    boosted=False,
                    boost_mode=None,
                    openrouter_reasoning_effort=role_reasoning_effort,
                )

                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=subscription_model,
                        provider=subscription_provider,
                        prompt=full_prompt,
                        response=response_content,
                        tokens_used=tokens_used,
                        duration_ms=duration_ms,
                        success=True,
                        error=None,
                        phase=self._current_autonomous_phase,
                    )

                await self._track_model_usage(subscription_model)
                self._clear_retryable_provider_backoff(subscription_provider, role_id, subscription_model)
                recent_cooldown = self._provider_recent_expired_cooldowns.get(subscription_provider)
                if recent_cooldown is not None:
                    self._provider_resume_pending.setdefault(
                        (subscription_provider, role_id, subscription_model),
                        {
                            **recent_cooldown,
                            "provider": subscription_provider,
                            "provider_label": subscription_label,
                            "role_id": role_id,
                            "model": subscription_model,
                            "workflow_mode": _retry_workflow_mode(role_id),
                        },
                    )
                await self._confirm_provider_usage_limit_resumed(
                    provider=subscription_provider,
                    provider_label=subscription_label,
                    role_id=role_id,
                    model=subscription_model,
                    task_id=task_id,
                )
                return result
              except SubscriptionUsageLimitError as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=subscription_model,
                        provider=subscription_provider,
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                cooldown_payload = self._mark_provider_cooldown(
                    e,
                    role_id=role_id,
                    model=subscription_model,
                    task_id=task_id,
                )
                if role_config.lm_studio_fallback_id:
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                        self._oauth_cooldown_fallback_roles.add(role_id)
                    await self._broadcast_provider_usage_limit(
                        cooldown_payload,
                        fallback_model=role_config.lm_studio_fallback_id,
                    )
                    logger.warning(
                        "%s usage limit reached for role '%s'; falling back to LM Studio model %s until provider reset",
                        subscription_label,
                        role_id,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_provider_usage_limit(cooldown_payload)
                    raise ProviderCooldownError(
                        provider=str(getattr(e, "provider", "") or subscription_provider),
                        provider_label=str(getattr(e, "provider_label", "") or subscription_label),
                        role_id=role_id,
                        model=subscription_model,
                        resets_at=cooldown_payload.get("cooldown_until") or e.resets_at,
                        resets_in_seconds=cooldown_payload.get("resets_in_seconds") or e.resets_in_seconds,
                        plan_type=e.plan_type,
                        message=str(cooldown_payload.get("message") or str(e)),
                    ) from e
              except SubscriptionEntitlementError as e:
                if (
                    role_config.lm_studio_fallback_id
                    and subscription_settings.entitlement_with_fallback == "fallback"
                ):
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                    logger.warning(
                        "%s entitlement failed for role '%s'; falling back to LM Studio model %s",
                        subscription_label,
                        role_id,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_unrecoverable_subscription_error(
                        provider=subscription_provider,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                        task_id=task_id,
                    )
                    raise self._as_provider_repair_error(
                        provider=subscription_provider,
                        provider_label=subscription_label,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                        reason="entitlement_required",
                        terminal_guidance=e.terminal_guidance or (
                            f"Repair or upgrade the {subscription_label} subscription entitlement, "
                            "then retry the workflow."
                        ),
                    ) from e
              except SubscriptionProviderError as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=subscription_model,
                        provider=subscription_provider,
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                if is_retryable_model_output_error(e):
                    raise
                context_rejected = _raise_if_caller_sheds_context(
                    e,
                    context_shed_pending=context_shed_pending,
                    provider=subscription_provider,
                    model=subscription_model,
                )
                if role_config.lm_studio_fallback_id:
                    # A rejected request setting or an oversized prompt belongs to this
                    # request, not to the credential or account, and resetting fallbacks
                    # cannot fix it, so only this call uses the fallback and later calls
                    # try the provider again.
                    call_only = context_rejected or isinstance(e, SubscriptionParameterRejectedError)
                    if not call_only and not is_transient_model_call_error(e):
                        async with self._state_lock:
                            self._role_fallback_state[role_id] = "lm_studio"
                    logger.warning(
                        "%s failed for role '%s'; falling back to LM Studio model %s%s",
                        subscription_label,
                        role_id,
                        role_config.lm_studio_fallback_id,
                        " for this call only" if call_only else "",
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    if _is_provider_context_length_error(e):
                        raise _typed_provider_context_error(
                            e,
                            provider=subscription_provider,
                            model=subscription_model,
                        ) from e
                    if is_transient_model_call_error(e):
                        raise self._as_retryable_provider_error(
                            provider=subscription_provider,
                            provider_label=subscription_label,
                            role_id=role_id,
                            model=subscription_model,
                            error=e,
                            route_kind="primary",
                            task_id=task_id,
                            configured_provider=role_config.provider,
                            configured_model=subscription_model,
                        ) from e
                    await self._broadcast_unrecoverable_subscription_error(
                        provider=subscription_provider,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                        task_id=task_id,
                    )
                    raise self._as_provider_repair_error(
                        provider=subscription_provider,
                        provider_label=subscription_label,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                        terminal_guidance=str(getattr(e, "terminal_guidance", "") or ""),
                    ) from e
              except Exception as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=subscription_model,
                        provider=subscription_provider,
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                if is_retryable_model_output_error(e):
                    raise
                context_rejected = _raise_if_caller_sheds_context(
                    e,
                    context_shed_pending=context_shed_pending,
                    provider=subscription_provider,
                    model=subscription_model,
                )
                if role_config.lm_studio_fallback_id:
                    if not context_rejected and (
                        subscription_settings.generic_error_fallback == "permanent"
                        or not is_transient_model_call_error(e)
                    ):
                        async with self._state_lock:
                            self._role_fallback_state[role_id] = "lm_studio"
                    logger.warning(
                        "%s error for role '%s': %s; falling back to LM Studio model %s",
                        subscription_label,
                        role_id,
                        e,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    if _is_provider_context_length_error(e):
                        raise _typed_provider_context_error(
                            e,
                            provider=subscription_provider,
                            model=subscription_model,
                        ) from e
                    if is_transient_model_call_error(e):
                        raise self._as_retryable_provider_error(
                            provider=subscription_provider,
                            provider_label=subscription_label,
                            role_id=role_id,
                            model=subscription_model,
                            error=e,
                            route_kind="primary",
                            task_id=task_id,
                            configured_provider=role_config.provider,
                            configured_model=subscription_model,
                        ) from e
                    await self._broadcast_unrecoverable_subscription_error(
                        provider=subscription_provider,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                        task_id=task_id,
                    )
                    if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                        raise
                    raise self._as_provider_repair_error(
                        provider=subscription_provider,
                        provider_label=subscription_label,
                        role_id=role_id,
                        model=subscription_model,
                        error=e,
                    ) from e

        if fallback_state == "openai_codex_oauth" and role_config:
            codex_model = role_config.model_id
            active_cooldown = self.get_provider_cooldown("openai_codex_oauth")
            if active_cooldown:
                if role_config.lm_studio_fallback_id:
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                        self._oauth_cooldown_fallback_roles.add(role_id)
                    await self._broadcast_oauth_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=codex_model,
                            task_id=task_id,
                        ),
                        fallback_model=role_config.lm_studio_fallback_id,
                    )
                    logger.warning(
                        "OpenAI Codex cooldown active for role '%s'; using local fallback model %s until reset",
                        role_id,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_oauth_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=codex_model,
                            task_id=task_id,
                        )
                    )
                    raise OAuthProviderCooldownError(
                        provider="openai_codex_oauth",
                        provider_label="OpenAI Codex",
                        role_id=role_id,
                        model=codex_model,
                        resets_at=active_cooldown.get("cooldown_until") or active_cooldown.get("resets_at"),
                        resets_in_seconds=active_cooldown.get("resets_in_seconds"),
                        plan_type=str(active_cooldown.get("plan_type") or ""),
                        message=str(active_cooldown.get("message") or ""),
                    )
            start_time = time.time()
            use_codex = not (
                model == role_config.lm_studio_fallback_id
                and self._role_fallback_state.get(role_id) == "lm_studio"
            )
            if use_codex:
                try:
                    logger.debug("Role %s using OpenAI Codex OAuth: %s", role_id, codex_model)
                    result = await self._with_hung_connection_watchdog(
                        openai_codex_client.generate_completion(
                            model=codex_model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                            response_format=response_format,
                            reasoning_effort=role_reasoning_effort,
                            tools=tools,
                            tool_choice=tool_choice,
                            cache_scope=await self._prompt_cache_scope(role_id, workflow_mode_hint),
                            retry_callback=self._provider_retry_callback(
                                role_id,
                                task_id=task_id,
                                configured_model=codex_model,
                                configured_provider=role_config.provider,
                            ),
                        ),
                        role_id=role_id,
                        model=codex_model,
                        provider="OpenAI Codex",
                        provider_id="openai_codex_oauth",
                        route_kind="primary",
                        task_id=task_id,
                    )
                    duration_ms = (time.time() - start_time) * 1000
                    if not result.get("choices"):
                        logger.error(
                            "OpenAI Codex response missing 'choices' after %.0fms - %s",
                            duration_ms,
                            _response_shape_for_logging(result),
                        )
                        raise ValueError(f"OpenAI Codex response missing 'choices' after {duration_ms:.0f}ms")

                    response_content = ""
                    tokens_used = None
                    if result.get("choices"):
                        response_content = extract_response_text(result, context=task_id)
                    if result.get("usage"):
                        tokens_used = result["usage"].get("total_tokens")
                        _pt = result["usage"].get("prompt_tokens")
                        _ct = result["usage"].get("completion_tokens")
                        if _pt is not None and _ct is not None:
                            token_tracker.track(codex_model, _pt, _ct)
                            await self._broadcast("token_usage_updated", token_tracker.get_stats())

                    result = self._annotate_response_with_call_metadata(
                        result,
                        task_id=task_id,
                        role_id=role_id,
                        configured_model=requested_model,
                        actual_model=codex_model,
                        configured_provider=role_config.provider,
                        actual_provider="openai_codex_oauth",
                        boosted=False,
                        boost_mode=None,
                        openrouter_reasoning_effort=role_reasoning_effort,
                    )

                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=codex_model,
                            provider="openai_codex_oauth",
                            prompt=full_prompt,
                            response=response_content,
                            tokens_used=tokens_used,
                            duration_ms=duration_ms,
                            success=True,
                            error=None,
                            phase=self._current_autonomous_phase,
                        )

                    await self._track_model_usage(codex_model)
                    self._clear_retryable_provider_backoff("openai_codex_oauth", role_id, codex_model)
                    recent_cooldown = self._provider_recent_expired_cooldowns.get(
                        "openai_codex_oauth"
                    )
                    if recent_cooldown is not None:
                        self._provider_resume_pending.setdefault(
                            ("openai_codex_oauth", role_id, codex_model),
                            {
                                **recent_cooldown,
                                "provider": "openai_codex_oauth",
                                "provider_label": "OpenAI Codex",
                                "role_id": role_id,
                                "model": codex_model,
                                "workflow_mode": _retry_workflow_mode(role_id),
                            },
                        )
                    await self._confirm_provider_usage_limit_resumed(
                        provider="openai_codex_oauth",
                        provider_label="OpenAI Codex",
                        role_id=role_id,
                        model=codex_model,
                        task_id=task_id,
                    )
                    return result

                except OAuthUsageLimitError as e:
                    duration_ms = (time.time() - start_time) * 1000
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=codex_model,
                            provider="openai_codex_oauth",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=str(e),
                            phase=self._current_autonomous_phase,
                        )
                    cooldown_payload = self._mark_oauth_provider_cooldown(
                        e,
                        role_id=role_id,
                        model=codex_model,
                        task_id=task_id,
                    )
                    if role_config.lm_studio_fallback_id:
                        async with self._state_lock:
                            self._role_fallback_state[role_id] = "lm_studio"
                            self._oauth_cooldown_fallback_roles.add(role_id)
                        await self._broadcast_oauth_usage_limit(
                            cooldown_payload,
                            fallback_model=role_config.lm_studio_fallback_id,
                        )
                        logger.warning(
                            "OpenAI Codex usage limit reached for role '%s'; falling back to LM Studio model %s until provider reset",
                            role_id,
                            role_config.lm_studio_fallback_id,
                        )
                        model = role_config.lm_studio_fallback_id
                    else:
                        await self._broadcast_oauth_usage_limit(cooldown_payload)
                        raise OAuthProviderCooldownError(
                            provider=e.provider,
                            provider_label=e.provider_label,
                            role_id=role_id,
                            model=codex_model,
                            resets_at=cooldown_payload.get("cooldown_until") or e.resets_at,
                            resets_in_seconds=cooldown_payload.get("resets_in_seconds") or e.resets_in_seconds,
                            plan_type=e.plan_type,
                            message=str(cooldown_payload.get("message") or str(e)),
                        ) from e
                except OpenAICodexError as e:
                    duration_ms = (time.time() - start_time) * 1000
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=codex_model,
                            provider="openai_codex_oauth",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=provider_live_activity_error_message(e),
                            phase=self._current_autonomous_phase,
                        )
                    if is_retryable_model_output_error(e):
                        raise
                    context_rejected = _raise_if_caller_sheds_context(
                        e,
                        context_shed_pending=context_shed_pending,
                        provider="openai_codex_oauth",
                        model=codex_model,
                    )
                    if isinstance(e, OpenAICodexUntimedUsageLimitError):
                        if role_config.lm_studio_fallback_id:
                            async with self._state_lock:
                                self._role_fallback_state[role_id] = "lm_studio"
                            logger.warning(
                                "OpenAI Codex usage limit has no reset for role '%s'; "
                                "using LM Studio model %s until manual provider reset",
                                role_id,
                                role_config.lm_studio_fallback_id,
                            )
                            model = role_config.lm_studio_fallback_id
                        else:
                            repair_error = self._as_provider_repair_error(
                                provider="openai_codex_oauth",
                                provider_label="OpenAI Codex",
                                role_id=role_id,
                                model=codex_model,
                                error=e,
                                reason="usage_limit_reached",
                                terminal_guidance=(
                                    "Wait for or restore the OpenAI Codex usage allowance, "
                                    "change this role's provider, or configure a local fallback."
                                ),
                            )
                            await self._broadcast_unrecoverable_codex_error(
                                role_id=role_id,
                                model=codex_model,
                                error=repair_error,
                                task_id=task_id,
                            )
                            raise repair_error from e
                    elif role_config.lm_studio_fallback_id:
                        if not (
                            context_rejected
                            or is_transient_model_call_error(e)
                            or _is_retryable_codex_completion_error(e)
                        ):
                            async with self._state_lock:
                                self._role_fallback_state[role_id] = "lm_studio"
                        logger.warning(
                            "OpenAI Codex failed for role '%s'; falling back to LM Studio model %s",
                            role_id,
                            role_config.lm_studio_fallback_id,
                        )
                        model = role_config.lm_studio_fallback_id
                    else:
                        if _is_provider_context_length_error(e):
                            raise _typed_provider_context_error(
                                e,
                                provider="openai_codex_oauth",
                                model=codex_model,
                            ) from e
                        if (
                            is_transient_model_call_error(e)
                            or _is_retryable_codex_completion_error(e)
                        ):
                            raise self._as_retryable_provider_error(
                                provider="openai_codex_oauth",
                                provider_label="OpenAI Codex",
                                role_id=role_id,
                                model=codex_model,
                                error=e,
                                route_kind="primary",
                                task_id=task_id,
                                configured_provider=role_config.provider,
                                configured_model=codex_model,
                            ) from e
                        await self._broadcast_unrecoverable_codex_error(
                            role_id=role_id,
                            model=codex_model,
                            error=e,
                            task_id=task_id,
                        )
                        raise self._as_provider_repair_error(
                            provider="openai_codex_oauth",
                            provider_label="OpenAI Codex",
                            role_id=role_id,
                            model=codex_model,
                            error=e,
                        ) from e
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    if self._autonomous_logger_callback:
                        full_prompt = self._prompt_for_logging(messages)
                        await self._autonomous_logger_callback(
                            task_id=task_id,
                            role_id=role_id,
                            model=codex_model,
                            provider="openai_codex_oauth",
                            prompt=full_prompt,
                            response="",
                            tokens_used=None,
                            duration_ms=duration_ms,
                            success=False,
                            error=provider_live_activity_error_message(e),
                            phase=self._current_autonomous_phase,
                        )
                    if is_retryable_model_output_error(e):
                        raise
                    context_rejected = _raise_if_caller_sheds_context(
                        e,
                        context_shed_pending=context_shed_pending,
                        provider="openai_codex_oauth",
                        model=codex_model,
                    )
                    if role_config.lm_studio_fallback_id:
                        if not context_rejected:
                            async with self._state_lock:
                                self._role_fallback_state[role_id] = "lm_studio"
                        logger.warning(
                            "OpenAI Codex error for role '%s': %s; falling back to LM Studio model %s",
                            role_id,
                            e,
                            role_config.lm_studio_fallback_id,
                        )
                        model = role_config.lm_studio_fallback_id
                    else:
                        if _is_provider_context_length_error(e):
                            raise _typed_provider_context_error(
                                e,
                                provider="openai_codex_oauth",
                                model=codex_model,
                            ) from e
                        if (
                            is_transient_model_call_error(e)
                            or _is_retryable_codex_completion_error(e)
                        ):
                            raise self._as_retryable_provider_error(
                                provider="openai_codex_oauth",
                                provider_label="OpenAI Codex",
                                role_id=role_id,
                                model=codex_model,
                                error=e,
                                route_kind="primary",
                                task_id=task_id,
                                configured_provider=role_config.provider,
                                configured_model=codex_model,
                            ) from e
                        await self._broadcast_unrecoverable_codex_error(
                            role_id=role_id,
                            model=codex_model,
                            error=e,
                            task_id=task_id,
                        )
                        if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                            raise
                        raise self._as_provider_repair_error(
                            provider="openai_codex_oauth",
                            provider_label="OpenAI Codex",
                            role_id=role_id,
                            model=codex_model,
                            error=e,
                        ) from e

        if fallback_state == "xai_grok_oauth" and role_config:
            xai_model = role_config.model_id
            active_cooldown = self.get_provider_cooldown("xai_grok_oauth")
            if active_cooldown:
                if role_config.lm_studio_fallback_id:
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                        self._oauth_cooldown_fallback_roles.add(role_id)
                    await self._broadcast_provider_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=xai_model,
                            task_id=task_id,
                        ),
                        fallback_model=role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_provider_usage_limit(
                        self._cooldown_payload_for_role(
                            active_cooldown,
                            role_id=role_id,
                            model=xai_model,
                            task_id=task_id,
                        )
                    )
                    raise ProviderCooldownError(
                        provider="xai_grok_oauth",
                        provider_label="xAI Grok",
                        role_id=role_id,
                        model=xai_model,
                        resets_at=active_cooldown.get("cooldown_until") or active_cooldown.get("resets_at"),
                        resets_in_seconds=active_cooldown.get("resets_in_seconds"),
                        plan_type=str(active_cooldown.get("plan_type") or ""),
                        message=str(active_cooldown.get("message") or ""),
                    )
            start_time = time.time()
            use_xai = not (
                model == role_config.lm_studio_fallback_id
                and self._role_fallback_state.get(role_id) == "lm_studio"
            )
            if use_xai:
              try:
                logger.debug("Role %s using xAI Grok OAuth: %s", role_id, xai_model)
                result = await self._with_hung_connection_watchdog(
                    xai_grok_client.generate_completion(
                        model=xai_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                        response_format=response_format,
                        reasoning_effort=role_reasoning_effort,
                        tools=tools,
                        tool_choice=tool_choice,
                        cache_scope=await self._prompt_cache_scope(role_id, workflow_mode_hint),
                        retry_callback=self._provider_retry_callback(
                            role_id,
                            task_id=task_id,
                            configured_model=xai_model,
                            configured_provider=role_config.provider,
                        ),
                    ),
                    role_id=role_id,
                    model=xai_model,
                    provider="xAI Grok",
                    provider_id="xai_grok_oauth",
                    route_kind="primary",
                    task_id=task_id,
                )
                duration_ms = (time.time() - start_time) * 1000
                if not result.get("choices"):
                    logger.error(
                        "xAI Grok response missing 'choices' after %.0fms - %s",
                        duration_ms,
                        _response_shape_for_logging(result),
                    )
                    raise ValueError(f"xAI Grok response missing 'choices' after {duration_ms:.0f}ms")

                response_content = ""
                tokens_used = None
                if result.get("choices"):
                    response_content = extract_response_text(result, context=task_id)
                if result.get("usage"):
                    tokens_used = result["usage"].get("total_tokens")
                    _pt = result["usage"].get("prompt_tokens")
                    _ct = result["usage"].get("completion_tokens")
                    if _pt is not None and _ct is not None:
                        token_tracker.track(xai_model, _pt, _ct)
                        await self._broadcast("token_usage_updated", token_tracker.get_stats())

                result = self._annotate_response_with_call_metadata(
                    result,
                    task_id=task_id,
                    role_id=role_id,
                    configured_model=requested_model,
                    actual_model=xai_model,
                    configured_provider=role_config.provider,
                    actual_provider="xai_grok_oauth",
                    boosted=False,
                    boost_mode=None,
                    openrouter_reasoning_effort=role_reasoning_effort,
                )

                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=xai_model,
                        provider="xai_grok_oauth",
                        prompt=full_prompt,
                        response=response_content,
                        tokens_used=tokens_used,
                        duration_ms=duration_ms,
                        success=True,
                        error=None,
                        phase=self._current_autonomous_phase,
                    )

                await self._track_model_usage(xai_model)
                self._clear_retryable_provider_backoff("xai_grok_oauth", role_id, xai_model)
                recent_cooldown = self._provider_recent_expired_cooldowns.get("xai_grok_oauth")
                if recent_cooldown is not None:
                    self._provider_resume_pending.setdefault(
                        ("xai_grok_oauth", role_id, xai_model),
                        {
                            **recent_cooldown,
                            "provider": "xai_grok_oauth",
                            "provider_label": "xAI Grok",
                            "role_id": role_id,
                            "model": xai_model,
                            "workflow_mode": _retry_workflow_mode(role_id),
                        },
                    )
                await self._confirm_provider_usage_limit_resumed(
                    provider="xai_grok_oauth",
                    provider_label="xAI Grok",
                    role_id=role_id,
                    model=xai_model,
                    task_id=task_id,
                )
                return result

              except XAIGrokUsageLimitError as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=xai_model,
                        provider="xai_grok_oauth",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                cooldown_payload = self._mark_provider_cooldown(
                    e,
                    role_id=role_id,
                    model=xai_model,
                    task_id=task_id,
                )
                if role_config.lm_studio_fallback_id:
                    async with self._state_lock:
                        self._role_fallback_state[role_id] = "lm_studio"
                        self._oauth_cooldown_fallback_roles.add(role_id)
                    await self._broadcast_provider_usage_limit(
                        cooldown_payload,
                        fallback_model=role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    await self._broadcast_provider_usage_limit(cooldown_payload)
                    raise ProviderCooldownError(
                        provider=e.provider,
                        provider_label=e.provider_label,
                        role_id=role_id,
                        model=xai_model,
                        resets_at=cooldown_payload.get("cooldown_until") or e.resets_at,
                        resets_in_seconds=(
                            cooldown_payload.get("resets_in_seconds")
                            or e.resets_in_seconds
                        ),
                        plan_type=e.plan_type,
                        message=str(cooldown_payload.get("message") or str(e)),
                    ) from e
              except XAIGrokError as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=xai_model,
                        provider="xai_grok_oauth",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                if is_retryable_model_output_error(e):
                    raise
                context_rejected = _raise_if_caller_sheds_context(
                    e,
                    context_shed_pending=context_shed_pending,
                    provider="xai_grok_oauth",
                    model=xai_model,
                )
                if role_config.lm_studio_fallback_id:
                    if not (context_rejected or is_transient_model_call_error(e)):
                        async with self._state_lock:
                            self._role_fallback_state[role_id] = "lm_studio"
                    logger.warning(
                        "xAI Grok failed for role '%s'; falling back to LM Studio model %s",
                        role_id,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    if isinstance(e, XAIGrokSpendingLimitError):
                        repair_error = ProviderRepairRequiredError(
                            provider="xai_grok_oauth",
                            provider_label="xAI Grok",
                            role_id=role_id,
                            model=xai_model,
                            reason="spending_limit_reached",
                            message=(
                                f"xAI Grok spending limit reached for role '{role_id}' "
                                "and no local fallback is configured."
                            ),
                            terminal_guidance=(
                                "Increase or restore the xAI Grok spending/subscription allowance, "
                                "change this role's provider, or configure a local fallback."
                            ),
                            configured_provider=role_config.provider,
                            configured_model=xai_model,
                            route_kind="primary",
                            task_id=task_id,
                        )
                        await self._broadcast_unrecoverable_xai_grok_error(
                            role_id=role_id,
                            model=xai_model,
                            error=repair_error,
                            task_id=task_id,
                        )
                        raise repair_error from e
                    if _is_provider_context_length_error(e):
                        raise _typed_provider_context_error(
                            e,
                            provider="xai_grok_oauth",
                            model=xai_model,
                        ) from e
                    if is_transient_model_call_error(e):
                        raise self._as_retryable_provider_error(
                            provider="xai_grok_oauth",
                            provider_label="xAI Grok",
                            role_id=role_id,
                            model=xai_model,
                            error=e,
                            route_kind="primary",
                            task_id=task_id,
                            configured_provider=role_config.provider,
                            configured_model=xai_model,
                        ) from e
                    await self._broadcast_unrecoverable_xai_grok_error(
                        role_id=role_id,
                        model=xai_model,
                        error=e,
                        task_id=task_id,
                    )
                    raise self._as_provider_repair_error(
                        provider="xai_grok_oauth",
                        provider_label="xAI Grok",
                        role_id=role_id,
                        model=xai_model,
                        error=e,
                    ) from e
              except Exception as e:
                duration_ms = (time.time() - start_time) * 1000
                if self._autonomous_logger_callback:
                    full_prompt = self._prompt_for_logging(messages)
                    await self._autonomous_logger_callback(
                        task_id=task_id,
                        role_id=role_id,
                        model=xai_model,
                        provider="xai_grok_oauth",
                        prompt=full_prompt,
                        response="",
                        tokens_used=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=provider_live_activity_error_message(e),
                        phase=self._current_autonomous_phase,
                    )
                if is_retryable_model_output_error(e):
                    raise
                context_rejected = _raise_if_caller_sheds_context(
                    e,
                    context_shed_pending=context_shed_pending,
                    provider="xai_grok_oauth",
                    model=xai_model,
                )
                if role_config.lm_studio_fallback_id:
                    if not (context_rejected or is_transient_model_call_error(e)):
                        async with self._state_lock:
                            self._role_fallback_state[role_id] = "lm_studio"
                    logger.warning(
                        "xAI Grok error for role '%s': %s; falling back to LM Studio model %s",
                        role_id,
                        e,
                        role_config.lm_studio_fallback_id,
                    )
                    model = role_config.lm_studio_fallback_id
                else:
                    if _is_provider_context_length_error(e):
                        raise _typed_provider_context_error(
                            e,
                            provider="xai_grok_oauth",
                            model=xai_model,
                        ) from e
                    if is_transient_model_call_error(e):
                        raise self._as_retryable_provider_error(
                            provider="xai_grok_oauth",
                            provider_label="xAI Grok",
                            role_id=role_id,
                            model=xai_model,
                            error=e,
                            route_kind="primary",
                            task_id=task_id,
                            configured_provider=role_config.provider,
                            configured_model=xai_model,
                        ) from e
                    await self._broadcast_unrecoverable_xai_grok_error(
                        role_id=role_id,
                        model=xai_model,
                        error=e,
                        task_id=task_id,
                    )
                    if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                        raise
                    raise self._as_provider_repair_error(
                        provider="xai_grok_oauth",
                        provider_label="xAI Grok",
                        role_id=role_id,
                        model=xai_model,
                        error=e,
                    ) from e

        if (
            fallback_state == "lm_studio"
            and role_config.provider != "lm_studio"
            and role_config.lm_studio_fallback_id
        ):
            model = role_config.lm_studio_fallback_id

        lm_studio_route_kind = "fallback" if role_config.provider != "lm_studio" else "primary"
        if lm_studio_route_kind == "fallback":
            # The local fallback takes its own temperature; the one resolved for the
            # cloud route may be none (Codex, Claude) or anchored on another model.
            local_provider, local_model = split_local_fallback(model)
            temperature = await self._resolve_call_temperature(
                provider=local_provider,
                model=local_model,
                role_temperature=role_config.temperature,
                variant=temperature_variant,
            )
        if lm_studio_route_kind == "fallback" and not system_config.generic_mode:
            fallback_provider, _label, fallback_model, fallback_kind = _local_fallback_route(model)
            fallback_client = get_api_key_subscription_client(fallback_provider)
            if fallback_client is not None:
                # The role's fallback names a model on a local server (vLLM), not LM Studio.
                return await self._complete_with_local_server_fallback(
                    fallback_client,
                    role_config=role_config,
                    role_id=role_id,
                    task_id=task_id,
                    requested_model=requested_model,
                    model=fallback_model,
                    route_kind=fallback_kind,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    workflow_mode_hint=workflow_mode_hint,
                )
        if system_config.generic_mode:
            raise ProviderRepairRequiredError(
                provider="lm_studio",
                provider_label="LM Studio",
                role_id=role_id,
                model=model,
                reason="provider_unavailable_in_generic_mode",
                message=(
                    f"Generic mode is OpenRouter-only; role '{role_id}' cannot use LM Studio."
                ),
                terminal_guidance=(
                    "Configure the role with provider='openrouter' and a valid "
                    "OpenRouter model and key."
                ),
                configured_provider=role_config.provider,
                configured_model=_configured_role_model(role_config),
                route_kind=lm_studio_route_kind,
                task_id=task_id,
            )

        # Use LM Studio (either configured as primary or fallen back)
        logger.debug(
            "Role %s using LM Studio: %s",
            redact_log_text(role_id, 120),
            redact_log_text(model, 160),
        )
        start_time = time.time()
        
        try:
            result = await self._with_hung_connection_watchdog(
                lm_studio_client.generate_completion(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    retry_callback=self._provider_retry_callback(
                        role_id,
                        route_kind=lm_studio_route_kind,
                        task_id=task_id,
                        configured_model=_configured_role_model(role_config),
                        configured_provider=role_config.provider,
                    ),
                    **kwargs
                ),
                role_id=role_id,
                model=model,
                provider="LM Studio",
                provider_id="lm_studio",
                route_kind=lm_studio_route_kind,
                task_id=task_id,
            )
            
            # Calculate duration and extract response
            duration_ms = (time.time() - start_time) * 1000
            
            # Check for missing choices
            if not result.get("choices"):
                logger.error(
                    "LM Studio response missing 'choices' after %.0fms - %s",
                    duration_ms,
                    _response_shape_for_logging(result),
                )
                raise ValueError(f"LM Studio response missing 'choices' after {duration_ms:.0f}ms")
            
            response_content = ""
            tokens_used = None
            lm_routing_metadata = lm_studio_client.extract_routing_metadata(result)
            actual_lm_studio_model = lm_routing_metadata.get("actual_model") or model
            if result.get("choices"):
                response_content = extract_response_text(result, context=task_id)
            if result.get("usage"):
                tokens_used = result["usage"].get("total_tokens")
                _pt = result["usage"].get("prompt_tokens")
                _ct = result["usage"].get("completion_tokens")
                if _pt is not None and _ct is not None:
                    token_tracker.track(actual_lm_studio_model, _pt, _ct)
                    await self._broadcast("token_usage_updated", token_tracker.get_stats())

            result = self._annotate_response_with_call_metadata(
                result,
                task_id=task_id,
                role_id=role_id,
                configured_model=requested_model,
                actual_model=actual_lm_studio_model,
                configured_provider=role_config.provider if role_config else configured_provider or "lm_studio",
                actual_provider="lm_studio",
                boosted=False,
                boost_mode=None,
            )
            
            # Log to autonomous API logger if callback set
            if self._autonomous_logger_callback:
                full_prompt = self._prompt_for_logging(messages)
                await self._autonomous_logger_callback(
                    task_id=task_id,
                    role_id=role_id,
                    model=actual_lm_studio_model,
                    provider="lm_studio",
                    prompt=full_prompt,
                    response=response_content,
                    tokens_used=tokens_used,
                    duration_ms=duration_ms,
                    success=True,
                    error=None,
                    phase=self._current_autonomous_phase
                )
            
            # Track model usage for Tier 3
            await self._track_model_usage(actual_lm_studio_model)
            
            return result
            
        except Exception as e:
            # Log LM Studio error to autonomous logger if callback set
            duration_ms = (time.time() - start_time) * 1000
            if self._autonomous_logger_callback:
                full_prompt = self._prompt_for_logging(messages)
                await self._autonomous_logger_callback(
                    task_id=task_id,
                    role_id=role_id,
                    model=model,
                    provider="lm_studio",
                    prompt=full_prompt,
                    response="",
                    tokens_used=None,
                    duration_ms=duration_ms,
                    success=False,
                    error=str(e),
                    phase=self._current_autonomous_phase
                )
            if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                raise
            if is_transient_model_call_error(e):
                raise self._as_retryable_provider_error(
                    provider="lm_studio",
                    provider_label="LM Studio",
                    role_id=role_id,
                    model=model,
                    error=e,
                    route_kind=lm_studio_route_kind,
                    task_id=task_id,
                    configured_provider=role_config.provider,
                    configured_model=_configured_role_model(role_config),
                ) from e
            raise self._as_provider_repair_error(
                provider="lm_studio",
                provider_label="LM Studio",
                role_id=role_id,
                model=model,
                error=e,
                reason="local_model_unavailable",
                terminal_guidance=(
                    "Start LM Studio, load the configured model with the configured "
                    "context window, or change this role's provider."
                ),
            ) from e
    
    async def _complete_with_local_server_fallback(
        self,
        client: Any,
        *,
        role_config: ModelConfig,
        role_id: str,
        task_id: str,
        requested_model: str,
        model: str,
        route_kind: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        response_format: Optional[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Any],
        workflow_mode_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serve one fallback call on a local server (vLLM) instead of LM Studio."""
        provider = client.provider_id
        label = client.provider_label
        configured_model = _configured_role_model(role_config)
        logger.debug(
            "Role %s using %s fallback: %s",
            redact_log_text(role_id, 120),
            label,
            redact_log_text(model, 160),
        )
        start_time = time.time()

        async def log_call(*, response: str, tokens_used: Optional[int], error: Optional[str]) -> None:
            if not self._autonomous_logger_callback:
                return
            await self._autonomous_logger_callback(
                task_id=task_id,
                role_id=role_id,
                model=model,
                provider=provider,
                prompt=self._prompt_for_logging(messages),
                response=response,
                tokens_used=tokens_used,
                duration_ms=(time.time() - start_time) * 1000,
                success=error is None,
                error=error,
                phase=self._current_autonomous_phase,
            )

        try:
            fallback_cache = await self._subscription_cache_kwargs(client, role_id, workflow_mode_hint)
            result = await self._with_hung_connection_watchdog(
                client.generate_completion(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=self._effective_max_tokens(max_tokens, role_config.max_output_tokens, role_id),
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    **fallback_cache,
                    retry_callback=self._provider_retry_callback(
                        role_id,
                        route_kind=route_kind,
                        task_id=task_id,
                        configured_model=configured_model,
                        configured_provider=role_config.provider,
                    ),
                ),
                role_id=role_id,
                model=model,
                provider=label,
                provider_id=provider,
                route_kind=route_kind,
                task_id=task_id,
            )
            if not result.get("choices"):
                duration_ms = (time.time() - start_time) * 1000
                logger.error(
                    "%s response missing 'choices' after %.0fms - %s",
                    label,
                    duration_ms,
                    _response_shape_for_logging(result),
                )
                raise ValueError(f"{label} response missing 'choices' after {duration_ms:.0f}ms")
            response_content = extract_response_text(result, context=task_id)
            usage = result.get("usage") or {}
            if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
                token_tracker.track(model, usage["prompt_tokens"], usage["completion_tokens"])
                await self._broadcast("token_usage_updated", token_tracker.get_stats())
            result = self._annotate_response_with_call_metadata(
                result,
                task_id=task_id,
                role_id=role_id,
                configured_model=requested_model,
                actual_model=model,
                configured_provider=role_config.provider,
                actual_provider=provider,
                boosted=False,
                boost_mode=None,
            )
            await log_call(response=response_content, tokens_used=usage.get("total_tokens"), error=None)
            await self._track_model_usage(model)
            return result
        except Exception as e:
            await log_call(response="", tokens_used=None, error=provider_live_activity_error_message(e))
            if isinstance(e, (ProviderRepairRequiredError, ProviderContextLengthError)):
                raise
            if is_retryable_model_output_error(e):
                raise
            if _is_provider_context_length_error(e):
                raise _typed_provider_context_error(e, provider=provider, model=model) from e
            if is_transient_model_call_error(e):
                raise self._as_retryable_provider_error(
                    provider=provider,
                    provider_label=label,
                    role_id=role_id,
                    model=model,
                    error=e,
                    route_kind=route_kind,
                    task_id=task_id,
                    configured_provider=role_config.provider,
                    configured_model=configured_model,
                ) from e
            raise self._as_provider_repair_error(
                provider=provider,
                provider_label=label,
                role_id=role_id,
                model=model,
                error=e,
                reason="local_model_unavailable",
                terminal_guidance=(
                    str(getattr(e, "terminal_guidance", "") or "")
                    or client.settings.repair_hint
                    or f"Check the {label} server that serves this role's fallback model, or change the fallback."
                ),
            ) from e

    async def _route_openrouter_free_tier_limit(
        self,
        error: OpenRouterUsageLimitError,
        *,
        role_id: str,
        model: str,
        fallback_model: str,
        task_id: str = "",
        configured_host_provider: str = "",
    ) -> str:
        """Enter the OpenRouter free-tier cooldown; return the local fallback or raise.

        Without a fallback the typed ``ProviderCooldownError`` reaches the owning
        workflow loop, which waits stop-aware until the reported reset.
        """
        cooldown_payload = self._mark_provider_cooldown(
            error,
            role_id=role_id,
            model=model,
            task_id=task_id,
        )
        if fallback_model:
            await self._broadcast_provider_usage_limit(
                cooldown_payload,
                fallback_model=fallback_model,
            )
            logger.warning(
                "OpenRouter daily free-model limit active for role '%s'; using local "
                "fallback model %s until reset",
                role_id,
                fallback_model,
            )
            return fallback_model
        await self._broadcast_provider_usage_limit(cooldown_payload)
        raise ProviderCooldownError(
            provider=error.provider,
            provider_label=error.provider_label,
            role_id=role_id,
            model=model,
            resets_at=cooldown_payload.get("cooldown_until") or error.resets_at,
            resets_in_seconds=(
                cooldown_payload.get("resets_in_seconds") or error.resets_in_seconds
            ),
            message=str(cooldown_payload.get("message") or str(error)),
            route_kind="primary",
            task_id=task_id,
            configured_provider="openrouter",
            configured_model=model,
            configured_host_provider=configured_host_provider,
        ) from error

    async def _confirm_openrouter_free_tier_resumed(
        self,
        *,
        role_id: str,
        model: str,
        task_id: str = "",
    ) -> None:
        """Record one resume activity after a free-tier call succeeds post-cooldown."""
        self.get_provider_cooldown("openrouter")  # moves an elapsed window to recent
        recent_cooldown = self._provider_recent_expired_cooldowns.get("openrouter")
        if recent_cooldown is not None:
            self._provider_resume_pending.setdefault(
                ("openrouter", role_id, model),
                {
                    **recent_cooldown,
                    "provider": "openrouter",
                    "provider_label": OPENROUTER_FREE_TIER_LABEL,
                    "role_id": role_id,
                    "model": model,
                    "workflow_mode": _retry_workflow_mode(role_id),
                },
            )
        await self._confirm_provider_usage_limit_resumed(
            provider="openrouter",
            provider_label=OPENROUTER_FREE_TIER_LABEL,
            role_id=role_id,
            model=model,
            task_id=task_id,
        )

    def _clear_openrouter_free_tier_cooldown(self) -> None:
        """Forget the OpenRouter free-tier cooldown and its per-role notices."""
        self._provider_cooldowns.pop("openrouter", None)
        self._provider_recent_expired_cooldowns.pop("openrouter", None)
        self._oauth_cooldown_notified = {
            key for key in self._oauth_cooldown_notified if not key.startswith("openrouter:")
        }

    async def _try_free_model_rotation(
        self,
        task_id: str,
        role_id: str,
        original_model: str,
        configured_model: str,
        configured_provider: str,
        messages: List[Dict[str, str]],
        role_temperature: Optional[float],
        max_tokens: int,
        response_format: Optional[Dict[str, str]],
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        has_lm_studio_fallback: bool = False,
        temperature_variant: int = 0,
        cache_scope: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Attempt free model rotation chain: looping -> auto-selector.
        Returns API result on success, None if all options exhausted.
        Each rotated model gets the role's temperature resolved for that model.

        A transient failure of one rotation route moves on to the next route.
        If no route succeeds and the role has no local fallback, the last
        transient failure is raised as a route-identified retryable error.
        """
        if not self._openrouter_client or openrouter_free_tier_resets_at() is not None:
            return None
        # (route-identified retryable error, the provider failure that caused it)
        last_transient_failure: Optional[tuple[Exception, BaseException]] = None

        # Step 1: Free Model Looping — iterate through available free models
        if free_model_manager.looping_enabled:
            tried_models = {original_model}
            while True:
                alt_model = free_model_manager.get_alternative_free_model(
                    original_model, skip_models=tried_models
                )
                if not alt_model or alt_model in tried_models:
                    break
                tried_models.add(alt_model)
                logger.info(f"Free model rotation: {original_model} -> {alt_model} for role {role_id}")
                await self._broadcast("free_model_rotated", _merge_route_fields({
                    "role_id": role_id,
                    "model": alt_model,
                    "provider": "openrouter",
                    "from_model": original_model,
                    "to_model": alt_model,
                    "reason": "rate_limit",
                    "configured_model": configured_model,
                    "configured_provider": configured_provider,
                }, self.route_identity_for_role(
                    role_id,
                    model=alt_model,
                    provider="openrouter",
                    route_kind="free_rotation",
                    task_id=task_id,
                    configured_host_provider="",
                )))
                try:
                    alt_temperature = await self._resolve_call_temperature(
                        provider="openrouter",
                        model=alt_model,
                        role_temperature=role_temperature,
                        variant=temperature_variant,
                    )
                    result = await self._with_hung_connection_watchdog(
                        self._openrouter_client.generate_completion(
                            model=alt_model,
                            messages=messages,
                            temperature=alt_temperature,
                            max_tokens=max_tokens,
                            response_format=response_format,
                            reasoning_effort=reasoning_effort,
                            tools=tools,
                            tool_choice=tool_choice,
                            cache_scope=cache_scope,
                            retry_callback=self._provider_retry_callback(
                                role_id,
                                route_kind="free_rotation",
                                task_id=task_id,
                                configured_model=configured_model,
                                configured_provider=configured_provider,
                                configured_host_provider="",
                            ),
                        ),
                        role_id=role_id,
                        model=alt_model,
                        provider="OpenRouter (free rotation)",
                        provider_id="openrouter",
                        route_kind="free_rotation",
                        task_id=task_id,
                        configured_host_provider="",
                    )
                    await self._track_model_usage(alt_model)
                    if result.get("usage"):
                        _pt = result["usage"].get("prompt_tokens")
                        _ct = result["usage"].get("completion_tokens")
                        if _pt is not None and _ct is not None:
                            token_tracker.track(alt_model, _pt, _ct)
                            await self._broadcast("token_usage_updated", token_tracker.get_stats())
                    result = self._annotate_response_with_call_metadata(
                        result,
                        task_id=task_id,
                        role_id=role_id,
                        configured_model=configured_model,
                        actual_model=alt_model,
                        configured_provider=configured_provider,
                        actual_provider="openrouter",
                        boosted=False,
                        boost_mode=None,
                        openrouter_reasoning_effort=reasoning_effort,
                    )
                    if free_model_manager.is_account_exhausted():
                        free_model_manager.clear_account_exhaustion()
                    self._clear_retryable_provider_backoff("openrouter", role_id, alt_model)
                    await self._confirm_openrouter_free_tier_resumed(
                        role_id=role_id,
                        model=alt_model,
                        task_id=task_id,
                    )
                    return result
                except OpenRouterUsageLimitError as inner_e:
                    # The daily limit is account-wide; every other free model
                    # would fail the same way.
                    logger.warning(
                        "Rotated model %s hit the daily free-model limit; ending free model rotation: %s",
                        alt_model,
                        inner_e,
                    )
                    break
                except RateLimitError:
                    free_model_manager.mark_model_failed(alt_model)
                    logger.warning(f"Rotated model {alt_model} also rate-limited, trying next")
                except CreditExhaustionError as inner_e:
                    logger.warning(f"Rotated model {alt_model} credit exhaustion: {inner_e}")
                    break
                except OpenRouterPrivacyPolicyError:
                    raise
                except ProviderContextLengthError as inner_e:
                    raise inner_e.with_route_context(
                        role_id=role_id,
                        task_id=task_id,
                        route_kind="free_rotation",
                        configured_provider=configured_provider,
                        configured_model=configured_model,
                    ) from inner_e
                except ProviderRouteError as inner_e:
                    routed = self._free_model_route_failure(
                        inner_e,
                        role_id=role_id,
                        task_id=task_id,
                        route_kind="free_rotation",
                        configured_provider=configured_provider,
                        configured_model=configured_model,
                    )
                    if not isinstance(routed, RetryableProviderError):
                        raise routed from inner_e
                    free_model_manager.mark_model_failed(alt_model)
                    last_transient_failure = (routed, inner_e)
                    if isinstance(inner_e.cause, httpx.ConnectError):
                        # OpenRouter itself is unreachable, so every other free
                        # model would fail the same way.
                        logger.warning(
                            "Rotated model %s could not reach OpenRouter; ending free model looping",
                            alt_model,
                        )
                        break
                    logger.warning(
                        "Rotated model %s transient provider failure, trying next: %s",
                        alt_model,
                        inner_e,
                    )
                except OpenRouterNoEndpointsError as inner_e:
                    free_model_manager.mark_model_failed(alt_model)
                    logger.warning(
                        "Rotated model %s has no available endpoint, trying next: %s",
                        alt_model,
                        inner_e,
                    )
                except (OpenRouterInvalidResponseError, OpenRouterRateLimitedError, ValueError) as inner_e:
                    free_model_manager.mark_model_failed(alt_model)
                    logger.warning(
                        "Rotated model %s failed provider call, trying next: %s",
                        alt_model,
                        inner_e,
                    )

        # Step 2: Auto-Selector Backup — try openrouter/free (it shares the
        # daily free-tier limit, so it is skipped while that window is active)
        if (
            free_model_manager.auto_selector_enabled
            and openrouter_free_tier_resets_at() is None
        ):
            auto_model = free_model_manager.AUTO_SELECTOR_MODEL
            logger.info(f"Trying auto-selector '{auto_model}' for role {role_id}")
            await self._broadcast("free_model_auto_selector_used", _merge_route_fields({
                "role_id": role_id,
                "model": auto_model,
                "provider": "openrouter",
                "original_model": original_model,
                "configured_model": configured_model,
                "configured_provider": configured_provider,
            }, self.route_identity_for_role(
                role_id,
                model=auto_model,
                provider="openrouter",
                route_kind="auto_selector",
                task_id=task_id,
                configured_host_provider="",
            )))
            try:
                auto_temperature = await self._resolve_call_temperature(
                    provider="openrouter",
                    model=auto_model,
                    role_temperature=role_temperature,
                    variant=temperature_variant,
                )
                result = await self._with_hung_connection_watchdog(
                    self._openrouter_client.generate_completion(
                        model=auto_model,
                        messages=messages,
                        temperature=auto_temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        reasoning_effort=reasoning_effort,
                        tools=tools,
                        tool_choice=tool_choice,
                        retry_callback=self._provider_retry_callback(
                            role_id,
                            route_kind="auto_selector",
                            task_id=task_id,
                            configured_model=configured_model,
                            configured_provider=configured_provider,
                            configured_host_provider="",
                        ),
                    ),
                    role_id=role_id,
                    model=auto_model,
                    provider="OpenRouter (auto-selector)",
                    provider_id="openrouter",
                    route_kind="auto_selector",
                    task_id=task_id,
                    configured_host_provider="",
                )
                await self._track_model_usage(auto_model)
                if result.get("usage"):
                    _pt = result["usage"].get("prompt_tokens")
                    _ct = result["usage"].get("completion_tokens")
                    if _pt is not None and _ct is not None:
                        token_tracker.track(auto_model, _pt, _ct)
                        await self._broadcast("token_usage_updated", token_tracker.get_stats())
                result = self._annotate_response_with_call_metadata(
                    result,
                    task_id=task_id,
                    role_id=role_id,
                    configured_model=configured_model,
                    actual_model=auto_model,
                    configured_provider=configured_provider,
                    actual_provider="openrouter",
                    boosted=False,
                    boost_mode=None,
                    openrouter_reasoning_effort=reasoning_effort,
                )
                if free_model_manager.is_account_exhausted():
                    free_model_manager.clear_account_exhaustion()
                self._clear_retryable_provider_backoff("openrouter", role_id, auto_model)
                await self._confirm_openrouter_free_tier_resumed(
                    role_id=role_id,
                    model=auto_model,
                    task_id=task_id,
                )
                return result
            except ProviderContextLengthError as inner_e:
                raise inner_e.with_route_context(
                    role_id=role_id,
                    task_id=task_id,
                    route_kind="auto_selector",
                    configured_provider=configured_provider,
                    configured_model=configured_model,
                ) from inner_e
            except ProviderRouteError as inner_e:
                routed = self._free_model_route_failure(
                    inner_e,
                    role_id=role_id,
                    task_id=task_id,
                    route_kind="auto_selector",
                    configured_provider=configured_provider,
                    configured_model=configured_model,
                )
                if not isinstance(routed, RetryableProviderError):
                    raise routed from inner_e
                last_transient_failure = (routed, inner_e)
                logger.warning(
                    "Auto-selector '%s' transient provider failure: %s",
                    auto_model,
                    inner_e,
                )
            except (RateLimitError, CreditExhaustionError) as inner_e:
                logger.warning(f"Auto-selector '{auto_model}' also failed: {inner_e}")
            except (OpenRouterRateLimitedError, ValueError) as inner_e:
                # No endpoint, invalid response or other typed provider failure:
                # never escape the caller's RateLimitError handler untyped.
                if is_transient_model_call_error(inner_e):
                    last_transient_failure = (
                        self._as_retryable_provider_error(
                            provider="openrouter",
                            provider_label="OpenRouter",
                            role_id=role_id,
                            model=auto_model,
                            error=inner_e,
                            route_kind="auto_selector",
                            task_id=task_id,
                            configured_provider=configured_provider,
                            configured_model=configured_model,
                            configured_host_provider="",
                        ),
                        inner_e,
                    )
                logger.warning(
                    "Auto-selector '%s' failed provider call: %s",
                    auto_model,
                    inner_e,
                )

        # With a local fallback the caller uses it; otherwise the last
        # transient route failure is retried by the workflow under its own route.
        if last_transient_failure is not None and not has_lm_studio_fallback:
            failure, cause = last_transient_failure
            raise failure from cause
        return None

    def _free_model_route_failure(
        self,
        error: ProviderRouteError,
        *,
        role_id: str,
        task_id: str,
        route_kind: str,
        configured_provider: str,
        configured_model: str,
    ) -> Exception:
        """Attach free-model route context; type transient failures for workflow retry."""
        routed = error.with_route_context(
            role_id=role_id,
            task_id=task_id,
            route_kind=route_kind,
            configured_provider=configured_provider,
            configured_model=configured_model,
        )
        if not is_transient_model_call_error(routed):
            return routed
        return self._as_retryable_provider_error(
            provider="openrouter",
            provider_label="OpenRouter",
            role_id=role_id,
            model=routed.route.model,
            error=routed,
            route_kind=route_kind,
            task_id=task_id,
            configured_provider=configured_provider,
            configured_model=configured_model,
            configured_host_provider="",
        )

    def get_fallback_state(self, role_id: str) -> str:
        """
        Get current fallback state for a role.
        
        Args:
            role_id: Role identifier
            
        Returns:
            "openrouter" or "lm_studio"
        """
        return self._role_fallback_state.get(role_id, "lm_studio")
    
    def get_all_fallback_states(self) -> Dict[str, str]:
        """
        Get fallback states for all configured roles.
        
        Returns:
            Dict mapping role_id to fallback state
        """
        return self._role_fallback_state.copy()
    
    async def reset_openrouter_fallbacks(self) -> Dict[str, str]:
        """
        Reset all roles that were originally configured for OpenRouter back to 'openrouter' state.
        Called when user adds credits and wants to retry OpenRouter without restarting.
        
        Returns:
            Dict of role_id -> new_state for roles that were reset
        """
        reset_roles = {}
        async with self._state_lock:
            self._clear_openrouter_free_tier_cooldown()
            for role_id, config in self._role_model_configs.items():
                if config.provider == "openrouter" and self._role_fallback_state.get(role_id) == "lm_studio":
                    self._role_fallback_state[role_id] = "openrouter"
                    reset_roles[role_id] = "openrouter"
                    logger.info(f"Reset role '{role_id}' back to OpenRouter (was fallen back to LM Studio)")
        
        if reset_roles:
            self._fallback_failed_notified.difference_update(reset_roles.keys())
            await self._broadcast("openrouter_fallbacks_reset", {
                "reset_roles": list(reset_roles.keys()),
                "message": f"Reset {len(reset_roles)} role(s) back to OpenRouter"
            })
        
        return reset_roles

    async def reset_provider_fallbacks(self, provider: str) -> Dict[str, str]:
        """Restore configured roles after a provider credential or service repair."""
        provider = str(provider or "").strip()
        if not provider:
            return {}
        reset_roles: Dict[str, str] = {}
        async with self._state_lock:
            self._provider_cooldowns.pop(provider, None)
            for role_id, config in self._role_model_configs.items():
                if config.provider != provider:
                    continue
                if self._role_fallback_state.get(role_id) != provider:
                    self._role_fallback_state[role_id] = provider
                    reset_roles[role_id] = provider
                self._oauth_cooldown_fallback_roles.discard(role_id)
        if reset_roles:
            self._fallback_failed_notified.difference_update(reset_roles.keys())
            self._oauth_error_notified = {
                key
                for key in self._oauth_error_notified
                if not key.startswith(f"{provider}:")
            }
            await self._broadcast(
                "provider_fallbacks_reset",
                {
                    "provider": provider,
                    "reset_roles": list(reset_roles),
                    "message": (
                        f"Restored {len(reset_roles)} role(s) to their configured provider."
                    ),
                },
            )
        return reset_roles

    async def reset_provider_failure_memory(self, *, reason: str = "") -> Dict[str, Any]:
        """Forget every earlier provider failure so the next call reaches the provider.

        Run on a user's Start, Stop or Clear (never on automatic restarts): usage-limit
        cooldowns of every provider, growing retry backoff, OpenRouter free-model
        cooldowns and account exhaustion, and roles moved to their local fallback.
        A limit that still holds is simply reported again by the provider.
        """
        async with self._state_lock:
            self._provider_failure_reset_generation += 1
            cleared_providers = sorted(self._provider_cooldowns)
            self._provider_cooldowns.clear()
            self._provider_recent_expired_cooldowns.clear()
            self._provider_resume_pending.clear()
            self._oauth_cooldown_notified.clear()
            self._oauth_cooldown_fallback_roles.clear()
            self._oauth_error_notified.clear()
            self._retryable_provider_backoff_state.clear()
            reset_roles: Dict[str, str] = {}
            for role_id, config in self._role_model_configs.items():
                configured = str(config.provider or "")
                state = self._role_fallback_state.get(role_id)
                if configured and state and state != configured:
                    self._role_fallback_state[role_id] = configured
                    reset_roles[role_id] = configured
            self._fallback_failed_notified.clear()
        free_model_manager.clear_account_exhaustion()
        free_model_manager.clear_failed_models()
        OpenRouterClient.clear_rate_limit_state()
        from backend.shared.provider_pause import resume_provider_pauses
        resume_provider_pauses()
        from backend.shared.provider_notification_store import clear_usage_limit_notifications
        try:
            await asyncio.to_thread(clear_usage_limit_notifications)
        except Exception:
            # The live state is already clear; the UI is still told below.
            logger.exception("Could not remove stored usage-limit notifications")
        if cleared_providers or reset_roles:
            logger.info(
                "Provider failure memory cleared (%s): cooldowns=%s, restored roles=%s",
                reason or "user action",
                cleared_providers,
                sorted(reset_roles),
            )
        await self._broadcast("provider_cooldowns_cleared", {
            "reason": reason,
            "providers": cleared_providers,
            "reset_roles": sorted(reset_roles),
            "message": "Earlier provider limits and errors were cleared; the next call tries the provider again.",
        })
        return {"providers": cleared_providers, "reset_roles": reset_roles}

    def active_provider_cooldowns(self) -> List[Dict[str, Any]]:
        """Return the provider usage-limit cooldowns still in force (for Save & Restart)."""
        active: List[Dict[str, Any]] = []
        for provider in list(self._provider_cooldowns):
            cooldown = self.get_provider_cooldown(provider)
            if not cooldown:
                continue
            entry = {key: value for key, value in cooldown.items() if key != "resets_in_seconds"}
            try:
                json.dumps(entry)
            except (TypeError, ValueError):
                entry = {
                    key: cooldown.get(key)
                    for key in ("provider", "provider_label", "role_id", "model", "reason", "cooldown_until", "resets_at")
                }
            active.append(entry)
        return active

    def restore_provider_cooldowns(self, entries: Any) -> List[str]:
        """Re-apply cooldowns saved by Save & Restart, dropping any already over."""
        restored: List[str] = []
        if not isinstance(entries, list):
            return restored
        now = int(time.time())
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            provider = str(entry.get("provider") or "").strip()
            try:
                cooldown_until = int(entry.get("cooldown_until") or entry.get("resets_at") or 0)
            except (TypeError, ValueError):
                continue
            if not provider or cooldown_until <= now:
                continue
            self._provider_cooldowns[provider] = {
                **entry,
                "provider": provider,
                "cooldown_until": cooldown_until,
                "resets_at": cooldown_until,
            }
            if provider == "openrouter":
                OpenRouterClient._free_tier_resets_at = cooldown_until
            restored.append(provider)
        return restored

    async def get_embeddings(self, texts: List[str], model: str = None) -> List[List[float]]:
        """Embed texts with LM Studio, then vLLM, then OpenRouter (see ``get_embeddings_in_space``)."""
        embeddings, _space = await self.get_embeddings_in_space(texts, model=model)
        return embeddings

    async def get_embeddings_in_space(
        self,
        texts: List[str],
        *,
        model: Optional[str] = None,
        embedding_space: Optional[str] = None,
    ) -> Tuple[List[List[float]], str]:
        """
        Embed texts and report the embedding space (provider and model) used.

        Vectors from different embedding models cannot share one index: their
        dimensions usually differ, and even equal-length vectors are not
        comparable. With no ``embedding_space``, LM Studio is tried first (local,
        free), then a configured vLLM embedding model (local, free), and
        OpenRouter is the last fallback. With an ``embedding_space``, only that
        provider and model are used: LM Studio or vLLM is retried with backoff
        instead of falling back, so an index built from one model's vectors
        never receives another model's vectors.

        Returns:
            (vectors, embedding_space)

        Raises:
            RuntimeError: If the required or every available provider fails
        """
        if system_config.generic_mode:
            provider_model = None if model in (None, rag_config.embedding_model) else model
            space = f"{EMBEDDING_SPACE_FASTEMBED}:{provider_model or FASTEMBED_MODEL_NAME}"
            self._require_embedding_space(embedding_space, space)
            if not texts:
                return [], space
            logger.debug("Generic mode enabled - using FastEmbed for embeddings")
            return await self._get_fastembed_provider(provider_model).embed(texts), space

        lm_studio_space = f"{EMBEDDING_SPACE_LM_STUDIO}:{model or rag_config.embedding_model}"
        openrouter_space = (
            f"{EMBEDDING_SPACE_OPENROUTER}:{model or OpenRouterClient.DEFAULT_EMBEDDING_MODEL}"
        )
        # vLLM serves its own configured embedding model, so a caller's model override
        # (an LM Studio/OpenRouter model name) never applies to it.
        vllm_space = vllm_client.embedding_space() if model in (None, rag_config.embedding_model) else None
        is_vllm_pinned = bool(embedding_space) and embedding_space.startswith(f"{EMBEDDING_SPACE_VLLM}:")
        if is_vllm_pinned and embedding_space != vllm_space:
            raise RuntimeError(
                f"Embeddings unavailable: this RAG index was built with {embedding_space}, but that vLLM "
                "embedding model is no longer set up. Add it again in Inference Connectivity > vLLM or "
                "clear the run to rebuild the index."
            )
        if embedding_space is not None and embedding_space not in (lm_studio_space, openrouter_space, vllm_space):
            self._require_embedding_space(embedding_space, lm_studio_space)
        if not texts:
            return [], embedding_space or lm_studio_space

        if embedding_space == openrouter_space:
            if not self._openrouter_client:
                raise RuntimeError(
                    "Embeddings unavailable: this RAG index was built with OpenRouter embeddings, "
                    "and OpenRouter is not configured. Add the OpenRouter API key again or clear "
                    "the run to rebuild the index."
                )
            return await self._openrouter_client.get_embeddings(texts, model), openrouter_space

        retry_callback = self._provider_retry_callback("embeddings", route_kind="embeddings")
        if is_vllm_pinned:
            try:
                embeddings = await vllm_client.get_embeddings(
                    texts,
                    retry_callback=retry_callback,
                    max_attempts=PINNED_VLLM_EMBEDDING_ATTEMPTS,
                )
            except Exception as vllm_error:
                raise RuntimeError(
                    "Embeddings unavailable: vLLM did not return embeddings "
                    f"([{type(vllm_error).__name__}] {vllm_error}). This RAG index was built with "
                    "vLLM's embedding model, and vectors from another embedding model cannot be "
                    "mixed into it, so MOTO is not falling back to another provider. Check that "
                    "the vLLM embedding server is running."
                ) from vllm_error
            return embeddings, vllm_space
        if embedding_space == lm_studio_space:
            try:
                embeddings = await lm_studio_client.get_embeddings(
                    texts,
                    model,
                    retry_callback=retry_callback,
                    max_attempts=PINNED_LM_STUDIO_EMBEDDING_ATTEMPTS,
                )
            except Exception as lm_error:
                raise RuntimeError(
                    "Embeddings unavailable: LM Studio did not return embeddings "
                    f"([{type(lm_error).__name__}] {lm_error}). This RAG index was built with "
                    "LM Studio's embedding model, and vectors from another embedding model cannot "
                    "be mixed into it, so MOTO is not falling back to OpenRouter. Check that "
                    "LM Studio is running with the embedding model loaded."
                ) from lm_error
            return embeddings, lm_studio_space

        # No index space yet: LM Studio first (local, free), then vLLM, then OpenRouter.
        try:
            return (
                await lm_studio_client.get_embeddings(
                    texts,
                    model,
                    quiet=vllm_space is not None,
                    retry_callback=retry_callback,
                ),
                lm_studio_space,
            )
        except Exception as lm_error:
            vllm_error: Optional[Exception] = None
            if vllm_space is not None:
                try:
                    return await vllm_client.get_embeddings(texts, retry_callback=retry_callback), vllm_space
                except Exception as exc:
                    vllm_error = exc
                    logger.warning("vLLM embeddings unavailable: [%s] %s", type(exc).__name__, exc)
            else:
                logger.warning(
                    "LM Studio embeddings unavailable: [%s] %s",
                    type(lm_error).__name__,
                    lm_error,
                )
            vllm_detail = f", vLLM error ({vllm_error})" if vllm_error is not None else ""

            # Fall back to OpenRouter if configured
            if self._openrouter_client:
                logger.info("Falling back to OpenRouter for embeddings")
                try:
                    return (
                        await self._openrouter_client.get_embeddings(texts, model),
                        openrouter_space,
                    )
                except Exception as or_error:
                    logger.error(f"OpenRouter embeddings also failed: {or_error}")
                    raise RuntimeError(
                        f"Embeddings unavailable: LM Studio error ({lm_error}){vllm_detail}, "
                        f"OpenRouter error ({or_error})"
                    )
            elif vllm_error is not None:
                raise RuntimeError(
                    f"Embeddings unavailable: LM Studio error ({lm_error}){vllm_detail}, and OpenRouter "
                    "is not configured. Start the vLLM embedding server or LM Studio, or configure an "
                    "OpenRouter API key."
                )
            else:
                raise RuntimeError(
                    "Embeddings unavailable: LM Studio is down and OpenRouter is not configured. "
                    "Please start LM Studio or configure OpenRouter API key."
                )

    @staticmethod
    def _require_embedding_space(required: Optional[str], available: str) -> None:
        if required is not None and required != available:
            raise RuntimeError(
                f"Embeddings unavailable: this RAG index was built with {required}, but only "
                f"{available} is available now. Clear the run to rebuild the index."
            )
    
    async def close(self):
        """Close all API clients."""
        if self._openrouter_client:
            await self._openrouter_client.close()
        # lm_studio_client is global singleton, don't close it here


# Global singleton instance
api_client_manager = APIClientManager()

