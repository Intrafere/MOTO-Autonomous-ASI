"""Registered API-key cloud providers, local servers, and their recovery adapters.

Each provider profile gets one ``SubscriptionApiKeyClient`` singleton and one
``ProviderAdapter`` registered with the shared provider-recovery registry, which
the provider conformance suite exercises for every registered provider. A local
server (vLLM) and the user-added OpenAI-compatible endpoints use client
subclasses and are routed like any other registered provider, but have their
own setup routes instead of the API-key routes.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from backend.shared.provider_errors import ProviderRouteIdentity
from backend.shared.provider_recovery.models import FailureKind, ProviderFailure
from backend.shared.provider_recovery.registry import ProviderRegistry
from backend.shared.subscription_providers.amazon_bedrock import AMAZON_BEDROCK_PROFILE
from backend.shared.subscription_providers.api_key_client import SubscriptionApiKeyClient
from backend.shared.subscription_providers.claude_api import CLAUDE_API_PROFILE
from backend.shared.subscription_providers.errors import (
    SubscriptionAuthError,
    SubscriptionContextLimitError,
    SubscriptionEntitlementError,
    SubscriptionParameterRejectedError,
    SubscriptionProviderError,
    SubscriptionUsageLimitError,
)
from backend.shared.subscription_providers.kimi_code import KIMI_CODE_PROFILE
from backend.shared.subscription_providers.metadata import (
    API_KEY_SUBSCRIPTION_PROVIDER_IDS,
    CUSTOM_ENDPOINT_PROVIDER_IDS,
    LOCAL_SERVER_PROVIDER_IDS,
)
from backend.shared.subscription_providers.openai_compatible import (
    OPENAI_COMPATIBLE_PROFILE,
    OpenAICompatibleClient,
)
from backend.shared.subscription_providers.profile import ApiKeyProviderProfile
from backend.shared.subscription_providers.sakana_fugu import SAKANA_FUGU_PROFILE
from backend.shared.subscription_providers.vllm import VLLM_PROFILE, VllmClient

_PROFILES: Tuple[ApiKeyProviderProfile, ...] = (
    SAKANA_FUGU_PROFILE,
    KIMI_CODE_PROFILE,
    CLAUDE_API_PROFILE,
    AMAZON_BEDROCK_PROFILE,
)

if tuple(sorted(profile.provider_id for profile in _PROFILES)) != tuple(sorted(API_KEY_SUBSCRIPTION_PROVIDER_IDS)):
    raise RuntimeError("Every API-key subscription provider in metadata needs exactly one registered profile.")

_CLIENTS: Dict[str, SubscriptionApiKeyClient] = {
    profile.provider_id: SubscriptionApiKeyClient(profile) for profile in _PROFILES
}
vllm_client = VllmClient(VLLM_PROFILE)
if (vllm_client.provider_id,) != LOCAL_SERVER_PROVIDER_IDS:
    raise RuntimeError("Every local-server provider in metadata needs exactly one registered client.")
_CLIENTS[vllm_client.provider_id] = vllm_client
openai_compatible_client = OpenAICompatibleClient(OPENAI_COMPATIBLE_PROFILE)
if (openai_compatible_client.provider_id,) != CUSTOM_ENDPOINT_PROVIDER_IDS:
    raise RuntimeError("Every custom-endpoint provider in metadata needs exactly one registered client.")
_CLIENTS[openai_compatible_client.provider_id] = openai_compatible_client


class SubscriptionProviderAdapter:
    """``ProviderAdapter`` over one API-key subscription client."""

    def __init__(self, client: SubscriptionApiKeyClient) -> None:
        self.client = client
        self.provider_id = client.provider_id
        self.provider_label = client.provider_label

    async def complete(self, **kwargs: Any) -> Dict[str, Any]:
        return await self.client.generate_completion(**kwargs)

    def classify_error(self, error: BaseException, **context: Any) -> ProviderFailure:
        route = ProviderRouteIdentity(
            provider=self.provider_id,
            model=str(context.get("model") or ""),
            role_id=str(context.get("role_id") or ""),
            task_id=str(context.get("task_id") or ""),
            route_kind="primary",
        )
        detail = str(error)
        status_code = getattr(error, "status_code", None)
        provider_code = str(getattr(error, "error_code", "") or "")
        if isinstance(error, SubscriptionUsageLimitError):
            return ProviderFailure(
                kind=FailureKind.TIMED_USAGE_LIMIT,
                route=route,
                safe_detail=detail,
                retry_after_seconds=error.resets_in_seconds,
                reset_at=error.resets_at,
                status_code=status_code,
                provider_code=provider_code,
                cause=error,
            )
        if isinstance(error, SubscriptionContextLimitError):
            kind = FailureKind.CONTEXT_LIMIT
        elif isinstance(error, SubscriptionEntitlementError):
            kind = FailureKind.ENTITLEMENT
        elif isinstance(error, SubscriptionAuthError):
            kind = FailureKind.AUTHENTICATION
        elif isinstance(error, SubscriptionParameterRejectedError):
            kind = FailureKind.INVALID_REQUEST
        elif isinstance(error, SubscriptionProviderError) and "connection failed after retries" in detail:
            kind = FailureKind.TRANSIENT_TRANSPORT
        else:
            kind = FailureKind.UNKNOWN_HARD
        return ProviderFailure(
            kind=kind,
            route=route,
            safe_detail=detail,
            status_code=status_code,
            provider_code=provider_code,
            fallback_eligible=kind != FailureKind.CONTEXT_LIMIT,
            cause=error,
        )


provider_adapter_registry = ProviderRegistry()
for _client in _CLIENTS.values():
    provider_adapter_registry.register(SubscriptionProviderAdapter(_client))


def get_api_key_subscription_client(provider_id: str) -> Optional[SubscriptionApiKeyClient]:
    """Return the registered client that serves a provider's roles (API key or local server)."""
    return _CLIENTS.get(str(provider_id or "").strip())


def api_key_subscription_clients() -> Tuple[SubscriptionApiKeyClient, ...]:
    """Return the API-key cloud clients (the ones with ``/api-key`` routes)."""
    return tuple(_CLIENTS[provider_id] for provider_id in API_KEY_SUBSCRIPTION_PROVIDER_IDS)


async def close_api_key_subscription_clients() -> None:
    for client in _CLIENTS.values():
        await client.close()
