"""Non-secret connectivity status and feature-toggle routes."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.api.routes.cloud_access import get_cloud_access_status
from backend.shared.boost_manager import boost_manager
from backend.shared.config import rag_config, system_config
from backend.shared.embedding_readiness import check_lm_studio_embedding_ready, check_vllm_availability
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.subscription_providers.metadata import (
    CLOUD_PROVIDER_IDS,
    CUSTOM_ENDPOINT_PROVIDER_IDS,
    LOCAL_SERVER_PROVIDER_IDS,
)
from backend.shared.subscription_providers.registry import openai_compatible_client
from backend.shared.proof_search.models import default_proof_search_corpora
from backend.shared.proof_search.search_service import proof_search_service
from backend.shared.proof_search.assistant_coordinator import assistant_proof_search_coordinator
from backend.shared.runtime_settings import (
    RuntimeSettingsError,
    save_connectivity_runtime_settings,
)
from backend.shared.syntheticlib4_client import syntheticlib4_client
from backend.shared.translation.service import DISPLAY_NAME as TRANSLATION_DISPLAY_NAME, translation_service
from backend.shared.syntheticlib_product import (
    get_syntheticlib_product_state,
    syntheticlib_runtime_allowed,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/connectivity", tags=["connectivity"])


class ConnectivityToggleRequest(BaseModel):
    syntheticlib4_enabled: bool | None = None
    agent_conversation_memory_enabled: bool | None = None
    wolfram_alpha_enabled: bool | None = None


class _BackgroundStatus:
    """Last result of a status probe that contacts a local server, refreshed off the request path.

    The status route is a fast lane: it only reads this in-memory value. Each read
    starts one refresh when none is running, so the following poll sees the newer result.
    """

    def __init__(
        self,
        name: str,
        probe: Callable[[], Awaitable[dict[str, Any]]],
        starting: dict[str, Any],
    ) -> None:
        self._name = name
        self._probe = probe
        self._starting = starting
        self._value: dict[str, Any] | None = None
        self._task: asyncio.Task[None] | None = None

    def read(self) -> dict[str, Any]:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._refresh())
        return dict(self._value if self._value is not None else self._starting)

    async def _refresh(self) -> None:
        try:
            self._value = await self._probe()
        except Exception as exc:
            logger.warning("Connectivity %s status refresh failed: %s", self._name, type(exc).__name__)


async def _lm_studio_status() -> dict[str, Any]:
    if system_config.generic_mode:
        return {
            "status": "inactive",
            "active": False,
            "available": False,
            "model_count": 0,
            "models": [],
            "has_embedding_model": False,
            "message": "LM Studio is disabled in hosted/generic mode.",
        }
    try:
        availability = await lm_studio_client.check_availability()
        embedding_status = await check_lm_studio_embedding_ready(timeout_seconds=3.0)
    except Exception as exc:
        return {
            "status": "inactive",
            "active": False,
            "available": False,
            "model_count": 0,
            "models": [],
            "has_embedding_model": False,
            "message": f"LM Studio status unavailable: {exc}",
        }
    active = bool(availability.get("available") and availability.get("has_models"))
    return {
        "status": "ACTIVE" if active else "inactive",
        "active": active,
        **availability,
        "has_embedding_model": bool(embedding_status.get("ready")),
        "embedding_ready": bool(embedding_status.get("ready")),
        "embedding_message": embedding_status.get("message"),
    }


async def _vllm_status() -> dict[str, Any]:
    inactive = {
        "status": "inactive",
        "active": False,
        "configured": False,
        "available": False,
        "model_count": 0,
        "models": [],
        "has_usable_chat_model": False,
        "has_embedding_model": False,
        "embedding_ready": False,
    }
    if system_config.generic_mode:
        return {**inactive, "message": "vLLM is disabled in hosted/generic mode."}
    try:
        availability = await check_vllm_availability(embedding_timeout_seconds=3.0)
    except Exception as exc:
        logger.warning("Connectivity vLLM status failed: %s", type(exc).__name__)
        return {**inactive, "message": "vLLM status is unavailable."}
    active = bool(
        availability.get("available")
        and (availability.get("has_usable_chat_model") or availability.get("embedding_ready"))
    )
    return {"status": "ACTIVE" if active else "inactive", "active": active, **availability}


_lm_studio_snapshot = _BackgroundStatus(
    "LM Studio",
    lambda: _lm_studio_status(),
    {
        "status": "starting",
        "active": False,
        "available": False,
        "model_count": 0,
        "models": [],
        "has_embedding_model": False,
        "embedding_ready": False,
        "message": "Checking LM Studio.",
    },
)
_vllm_snapshot = _BackgroundStatus(
    "vLLM",
    lambda: _vllm_status(),
    {
        "status": "starting",
        "active": False,
        "configured": False,
        "available": False,
        "model_count": 0,
        "models": [],
        "has_usable_chat_model": False,
        "has_embedding_model": False,
        "embedding_ready": False,
        "message": "Checking the vLLM servers.",
    },
)


async def _cached_lm_studio_status() -> dict[str, Any]:
    if system_config.generic_mode:
        return await _lm_studio_status()
    return _lm_studio_snapshot.read()


async def _cached_vllm_status() -> dict[str, Any]:
    if system_config.generic_mode:
        return await _vllm_status()
    return _vllm_snapshot.read()


def _openai_compatible_status() -> dict[str, Any]:
    """Saved endpoint setup only; never contacts an endpoint."""
    if system_config.generic_mode:
        return {
            "status": "inactive",
            "active": False,
            "configured": False,
            "endpoint_count": 0,
            "model_count": 0,
            "message": "OpenAI-compatible endpoints are disabled in hosted/generic mode.",
        }
    try:
        endpoints = openai_compatible_client.endpoints()
    except Exception as exc:
        logger.warning("Connectivity OpenAI-compatible status failed: %s", type(exc).__name__)
        endpoints = ()
    model_count = sum(len(endpoint.models) for endpoint in endpoints)
    active = bool(endpoints) and model_count > 0
    return {
        "status": "ACTIVE" if active else "inactive",
        "active": active,
        "configured": bool(endpoints),
        "endpoint_count": len(endpoints),
        "model_count": model_count,
    }


async def _openrouter_oauth_status() -> dict[str, Any]:
    try:
        cloud_status = await get_cloud_access_status()
    except Exception as exc:
        logger.warning("Connectivity cloud access status failed: %s", exc)
        cloud_status = {"providers": {}}
    providers = cloud_status.get("providers") or {}
    openrouter_configured = bool(rag_config.openrouter_api_key)
    oauth_configured = any(
        bool((providers.get(provider_id) or {}).get("configured"))
        for provider_id in CLOUD_PROVIDER_IDS
        if provider_id not in LOCAL_SERVER_PROVIDER_IDS and provider_id not in CUSTOM_ENDPOINT_PROVIDER_IDS
    )
    active = openrouter_configured or oauth_configured
    return {
        "status": "ACTIVE" if active else "inactive",
        "active": active,
        "openrouter_configured": openrouter_configured,
        "oauth_configured": oauth_configured,
        "providers": providers,
    }


def _indexed_corpus_counts() -> dict[str, int] | None:
    """Return in-memory indexed record counts for the enabled corpora, or None before the first count.

    Never walks the proof stores or rebuilds the index on the request path; it
    schedules that freshness check in the background for the next poll.
    """
    proof_search_service.refresh_corpus_counts_in_background()
    counts = proof_search_service.cached_corpus_counts()
    if counts is None:
        return None
    enabled = set(default_proof_search_corpora())
    return {corpus: count for corpus, count in counts.items() if corpus in enabled}


async def _syntheticlib4_status() -> dict[str, Any]:
    enabled = bool(system_config.syntheticlib4_enabled)
    if not syntheticlib_runtime_allowed():
        return {
            "status": "coming soon",
            "enabled": enabled,
            "ready": False,
            "product_state": get_syntheticlib_product_state().value,
            "runtime_available": False,
            "message": "SyntheticLib is not launched. Private runtime access is disabled.",
        }
    if not enabled:
        return {
            "status": "disabled",
            "enabled": False,
            "ready": False,
            "message": "SyntheticLib4 proof-corpus retrieval is disabled for new runs.",
        }
    corpus_counts = _indexed_corpus_counts()
    index_failure = proof_search_service.corpus_count_refresh_failure()
    if index_failure is not None:
        return {
            "status": "error",
            "enabled": True,
            "ready": False,
            "message": f"SyntheticLib4 status failed: {index_failure}",
        }
    if corpus_counts is None:
        return {
            "status": "starting",
            "enabled": True,
            "ready": False,
            "message": "Checking the SyntheticLib4 proof-search index.",
        }
    try:
        account_status, manifest, proof_count, validation = await asyncio.gather(
            asyncio.to_thread(syntheticlib4_client.get_status),
            asyncio.to_thread(syntheticlib4_client.get_release_manifest),
            asyncio.to_thread(lambda: len(syntheticlib4_client.load_proof_metadata())),
            asyncio.to_thread(syntheticlib4_client.validate_local_snapshot),
        )
    except Exception as exc:
        return {
            "status": "error",
            "enabled": True,
            "ready": False,
            "message": f"SyntheticLib4 status failed: {exc}",
        }
    indexed_records = int(corpus_counts.get("syntheticlib4") or 0)
    validation_ok = bool(validation.get("valid", False))
    ready = proof_count > 0 and validation_ok and indexed_records > 0
    outdated = _syntheticlib4_is_outdated(account_status, ready=ready)
    status_label = "outdated" if outdated else ("ready" if ready else "not ready")
    return {
        "status": status_label,
        "enabled": True,
        "ready": ready,
        "outdated": outdated,
        "credential_configured": bool(account_status.get("credential_configured")),
        "auth_mode": account_status.get("auth_mode"),
        "release_id": manifest.get("release_id", ""),
        "proof_count": proof_count,
        "indexed_records": indexed_records,
        "validation": validation,
        "message": (
            "SyntheticLib4 is using a valid cached snapshot, but subscription/update access is unavailable."
            if outdated
            else (
                "SyntheticLib4 local proof corpus is ready."
                if ready
                else "SyntheticLib4 is enabled, but the snapshot/index is not ready."
            )
        ),
    }


def _syntheticlib4_is_outdated(account_status: dict[str, Any], *, ready: bool) -> bool:
    """Return True when a usable cached snapshot cannot refresh from live access."""
    if not ready:
        return False
    for field in ("authenticated", "membership_active", "subscription_active", "access_active"):
        if account_status.get(field) is False:
            return True
    if _syntheticlib4_access_expired(account_status.get("access_expires_at")):
        return True
    for field in ("last_refresh_error", "refresh_error", "update_error"):
        if str(account_status.get(field) or "").strip():
            return True
    status_text = str(account_status.get("status") or account_status.get("subscription_status") or "").strip().lower()
    if status_text in {
        "expired",
        "inactive",
        "unauthorized",
        "forbidden",
        "quota_exhausted",
        "refresh_failed",
        "update_failed",
    }:
        return True

    credential_configured = bool(account_status.get("credential_configured"))
    auth_mode = str(account_status.get("auth_mode") or "").strip().lower()
    has_live_access_intent = credential_configured or auth_mode in {
        "api_key",
        "oauth",
        "hosted_oauth",
        "subscription",
    }
    if not has_live_access_intent:
        return False
    return False


def _syntheticlib4_access_expired(value: Any) -> bool:
    raw_value = str(value or "").strip()
    if not raw_value:
        return False
    normalized = raw_value.replace("Z", "+00:00")
    try:
        expires_at = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= datetime.now(timezone.utc)


async def _agent_conversation_memory_status() -> dict[str, Any]:
    enabled = bool(system_config.agent_conversation_memory_enabled)
    if not enabled:
        return {
            "status": "disabled",
            "enabled": False,
            "ready": False,
            "message": "Local agent proof/history memory is disabled for new runs.",
        }
    corpus_counts = _indexed_corpus_counts()
    index_failure = proof_search_service.corpus_count_refresh_failure()
    if index_failure is not None:
        return {
            "status": "error",
            "enabled": True,
            "ready": False,
            "message": f"Local agent proof/history memory status failed: {index_failure}",
        }
    if corpus_counts is None:
        return {
            "status": "ready",
            "enabled": True,
            "ready": True,
            "message": "All stored proofs in memory are ready for AI proof-search retrieval.",
        }
    local_counts = {
        corpus: count
        for corpus, count in corpus_counts.items()
        if corpus in {"moto", "manual", "leanoj"}
    }
    return {
        "status": "ready",
        "enabled": True,
        "ready": True,
        "local_records": sum(local_counts.values()),
        "local_corpora": local_counts,
        "message": "All stored proofs in memory are ready for AI proof-search retrieval.",
    }


def _wolfram_status() -> dict[str, Any]:
    has_key = bool(system_config.wolfram_alpha_api_key)
    active = bool(system_config.wolfram_alpha_enabled and has_key)
    return {
        "status": "ready" if active else "inactive",
        "enabled": bool(system_config.wolfram_alpha_enabled),
        "active": active,
        "has_key": has_key,
        "message": (
            "Wolfram Alpha tool calls are enabled."
            if active
            else "Wolfram Alpha is disabled or no App ID is configured."
        ),
    }


def _auto_translate_status() -> dict[str, Any]:
    """Return the in-memory Auto Top-p Translate summary; never touches disk or models."""
    try:
        return translation_service.connectivity_summary()
    except Exception as exc:
        logger.warning("Connectivity Auto Top-p Translate status failed: %s", type(exc).__name__)
        return {
            "status": "error",
            "enabled": False,
            "active": False,
            "message": f"{TRANSLATION_DISPLAY_NAME} status is unavailable.",
            "languages": [],
            "pending_units": 0,
        }


def _workflow_is_active() -> bool:
    """Return True when a top-level workflow is active."""
    try:
        from backend.aggregator.core.coordinator import coordinator
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
        from backend.compiler.core.compiler_coordinator import compiler_coordinator
        from backend.leanoj.core.leanoj_coordinator import leanoj_coordinator

        return bool(
            coordinator.is_running
            or compiler_coordinator.is_running
            or autonomous_coordinator.is_active
            or leanoj_coordinator.is_active
        )
    except Exception as exc:
        logger.warning("Connectivity workflow activity check failed: %s", exc)
        return True


@router.get("/status")
async def get_connectivity_status() -> dict[str, Any]:
    """Return non-secret provider and optional-skill connectivity state."""
    openrouter_oauth, lm_studio, vllm, syntheticlib4, agent_memory = await asyncio.gather(
        _openrouter_oauth_status(),
        _cached_lm_studio_status(),
        _cached_vllm_status(),
        _syntheticlib4_status(),
        _agent_conversation_memory_status(),
    )
    return {
        "success": True,
        "generic_mode": system_config.generic_mode,
        "inference": {
            "openrouter_oauth": openrouter_oauth,
            "lm_studio": lm_studio,
            "vllm": vllm,
            "openai_compatible": _openai_compatible_status(),
        },
        "skills": {
            "syntheticlib4": syntheticlib4,
            "agent_conversation_memory": agent_memory,
            "wolfram_alpha": _wolfram_status(),
            "auto_translate": _auto_translate_status(),
        },
        "boost": boost_manager.get_boost_status(),
    }


@router.post("/toggles")
async def update_connectivity_toggles(request: ConnectivityToggleRequest) -> dict[str, Any]:
    """Update non-secret optional-skill toggles without clearing credentials."""
    if _workflow_is_active():
        raise HTTPException(
            status_code=409,
            detail="Stop the active workflow before changing run-level connectivity toggles.",
        )

    if request.syntheticlib4_enabled is not None:
        system_config.syntheticlib4_enabled = bool(request.syntheticlib4_enabled)
    if request.agent_conversation_memory_enabled is not None:
        system_config.agent_conversation_memory_enabled = bool(request.agent_conversation_memory_enabled)
        if not system_config.agent_conversation_memory_enabled:
            await assistant_proof_search_coordinator.stop_all(
                clear_packs=True,
                broadcast=True,
                reason="agent_conversation_memory_disabled",
            )
            await assistant_proof_search_coordinator.clear_cooldown_state()
    if request.wolfram_alpha_enabled is not None:
        system_config.wolfram_alpha_enabled = bool(request.wolfram_alpha_enabled)

    try:
        save_connectivity_runtime_settings()
    except RuntimeSettingsError as exc:
        logger.exception("Failed to persist connectivity toggles")
        raise HTTPException(
            status_code=500,
            detail="Failed to save connectivity settings; see the backend log.",
        ) from exc

    return await get_connectivity_status()

