"""Which reasoning effort each provider route sends, and the next lower one.

``auto`` means the highest effort a provider and model allow. When a reply at
that effort reaches the output limit before any answer, the router resends at
the next lower effort the same route really offers. Every provider maps the
shared effort names onto its own levels, so "next lower" is decided from what
the route would send, never from the shared names alone.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

from backend.shared.log_redaction import redact_log_text
from backend.shared.openai_codex_client import openai_codex_client
from backend.shared.openrouter_client import OpenRouterClient
from backend.shared.subscription_providers.registry import get_api_key_subscription_client
from backend.shared.xai_grok_client import XAIGrokClient

logger = logging.getLogger(__name__)

AUTO_EFFORT = "auto"
# Lowest to highest; "none" and "minimal" are never chosen by a step-down.
EFFORT_ORDER: Tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Efforts a step-down may request, highest first. It never turns reasoning off.
STEP_DOWN_REQUESTS: Tuple[str, ...] = ("xhigh", "high", "medium", "low")


def is_auto_effort(requested: Optional[str]) -> bool:
    return str(requested or "").strip().lower() == AUTO_EFFORT


def effort_rank(effort: Optional[str]) -> int:
    """Position of a sent effort from lowest to highest, or -1 when it is not a level."""
    value = str(effort or "").strip().lower()
    return EFFORT_ORDER.index(value) if value in EFFORT_ORDER else -1


async def sent_reasoning_effort(provider: str, model: str, requested: Optional[str]) -> Optional[str]:
    """Return the effort ``provider`` sends for ``requested``, or None when it sends none.

    A route with no effort setting (local servers, models without one) returns
    None. So does a lookup that fails: an unknown route is never stepped down.
    """
    value = str(requested or "").strip().lower()
    route = str(provider or "").strip().lower()
    if not value or not route:
        return None
    try:
        if route == "openrouter":
            return (OpenRouterClient.reasoning_config(value) or {}).get("effort")
        if route == "xai_grok_oauth":
            return XAIGrokClient._reasoning_effort(value)
        if route == "openai_codex_oauth":
            codex_model, codex_effort = openai_codex_client._resolve_model_request(model, value)
            metadata = await openai_codex_client._model_reasoning_metadata(codex_model)
            supported = list((metadata or {}).get("supported_reasoning_levels") or [])
            if is_auto_effort(codex_effort):
                return next((level for level in reversed(EFFORT_ORDER) if level in supported), None)
            return codex_effort if codex_effort in supported else None
        client = get_api_key_subscription_client(route)
        if client is not None:
            return client.profile.normalize_reasoning_effort(value, model=model)
    except Exception as exc:
        logger.info(
            "Reasoning effort for %s could not be resolved (%s); no step-down applies.",
            redact_log_text(route, 120),
            type(exc).__name__,
        )
    return None


async def next_lower_effort(
    provider: str,
    model: str,
    current_request: Optional[str],
) -> Optional[Tuple[str, str, str]]:
    """Return ``(current_sent, lower_request, lower_sent)`` for the route, or None.

    ``lower_request`` is the effort to ask for next and ``lower_sent`` the level
    the route sends for it, which is strictly below what it sent before.
    """
    current_sent = await sent_reasoning_effort(provider, model, current_request)
    current_rank = effort_rank(current_sent)
    if current_rank < 0:
        return None
    for candidate in STEP_DOWN_REQUESTS:
        candidate_sent = await sent_reasoning_effort(provider, model, candidate)
        if 0 <= effort_rank(candidate_sent) < current_rank and effort_rank(candidate_sent) >= effort_rank("low"):
            return str(current_sent), candidate, str(candidate_sent)
    return None
