"""A user's Start, Stop or Clear retries every provider; Save & Restart keeps cooldowns."""
from __future__ import annotations

import asyncio
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import middleware
from backend.api import provider_failure_reset
from backend.api.middleware import DESKTOP_API_TOKEN_HEADER, setup_middleware
from backend.shared import provider_notification_store as store
from backend.shared.api_client_manager import APIClientManager, ProviderCooldownError
from backend.shared.config import system_config
from backend.shared.free_model_manager import free_model_manager
from backend.shared.models import ModelConfig
from backend.shared.openrouter_client import OpenRouterClient
from backend.shared.user_action_scope import (
    begin_user_request,
    end_user_request,
    in_user_request,
)

TOKEN = "test-desktop-token"


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    monkeypatch.setattr(system_config, "agent_conversation_memory_enabled", False)
    events: list[tuple[str, dict]] = []
    instance = APIClientManager()

    async def _record(event, data=None):
        events.append((event, data or {}))

    instance.set_broadcast_callback(_record)
    instance.events = events
    yield instance
    OpenRouterClient.clear_rate_limit_state()
    free_model_manager.clear_account_exhaustion()
    free_model_manager.clear_failed_models()


def _cooldown(provider: str, seconds: int = 3600) -> dict:
    until = int(time.time()) + seconds
    return {"provider": provider, "provider_label": provider, "role_id": "r",
            "model": "m", "reason": "usage_limit_reached",
            "cooldown_until": until, "resets_at": until}


@pytest.mark.asyncio
async def test_reset_forgets_every_provider_failure(manager):
    manager._provider_cooldowns["openai_codex_oauth"] = _cooldown("openai_codex_oauth")
    manager._provider_cooldowns["kimi_code"] = _cooldown("kimi_code")
    manager._retryable_provider_backoff_state["openrouter|r|m|x"] = 4
    manager._role_model_configs["agg_sub1"] = ModelConfig(provider="openai_codex_oauth", model_id="gpt")
    manager._role_fallback_state["agg_sub1"] = "lm_studio"
    manager._oauth_cooldown_fallback_roles.add("agg_sub1")
    OpenRouterClient._free_tier_resets_at = int(time.time()) + 3600
    OpenRouterClient._rate_limited_models["x:free"] = time.time()
    free_model_manager.mark_account_exhausted()
    store.record_provider_notification(
        "oauth_provider_usage_limited",
        {**_cooldown("openai_codex_oauth"), "message": "limit"},
    )

    result = await manager.reset_provider_failure_memory(reason="autonomous_start")

    assert result["providers"] == ["kimi_code", "openai_codex_oauth"]
    assert not manager.is_provider_cooling_down("openai_codex_oauth")
    assert manager._retryable_provider_backoff_state == {}
    assert manager._role_fallback_state["agg_sub1"] == "openai_codex_oauth"
    assert not manager._oauth_cooldown_fallback_roles
    assert OpenRouterClient.free_tier_resets_at() is None
    assert OpenRouterClient._rate_limited_models == {}
    assert not free_model_manager.is_account_exhausted()
    assert not [n for n in store.list_provider_notifications() if n.get("reason") == "usage_limit_reached"]
    assert manager.events[-1][0] == "provider_cooldowns_cleared"


@pytest.mark.asyncio
async def test_clearing_a_cooldown_ends_a_running_wait_at_once(manager):
    manager._provider_cooldowns["openai_codex_oauth"] = _cooldown("openai_codex_oauth", 3600)
    error = ProviderCooldownError(
        provider="openai_codex_oauth", provider_label="Codex",
        role_id="agg_sub1", model="gpt", resets_at=None, resets_in_seconds=3600,
    )
    waiter = asyncio.create_task(manager.wait_for_provider_cooldown(error, role_id="agg_sub1"))
    await asyncio.sleep(0.2)
    assert not waiter.done()
    await manager.reset_provider_failure_memory(reason="test")
    await asyncio.wait_for(waiter, timeout=3)


def test_save_and_restart_round_trip_keeps_only_live_cooldowns(manager):
    manager._provider_cooldowns["openai_codex_oauth"] = _cooldown("openai_codex_oauth")
    manager._provider_cooldowns["openrouter"] = _cooldown("openrouter")
    saved = manager.active_provider_cooldowns()
    assert {entry["provider"] for entry in saved} == {"openai_codex_oauth", "openrouter"}

    fresh = APIClientManager()
    expired = _cooldown("xai_grok_oauth", -5)
    restored = fresh.restore_provider_cooldowns(saved + [expired, "junk", {"provider": ""}])
    assert sorted(restored) == ["openai_codex_oauth", "openrouter"]
    assert fresh.is_provider_cooling_down("openai_codex_oauth")
    assert not fresh.is_provider_cooling_down("xai_grok_oauth")
    assert OpenRouterClient.free_tier_resets_at() is not None
    assert fresh.restore_provider_cooldowns(None) == []


@pytest.mark.asyncio
async def test_save_and_restart_plan_carries_the_cooldowns(manager, monkeypatch):
    from backend.api import save_and_restart as module
    from backend.shared import api_client_manager as acm

    monkeypatch.setattr(acm, "api_client_manager", manager)
    manager._provider_cooldowns["openai_codex_oauth"] = _cooldown("openai_codex_oauth")
    assert [c["provider"] for c in module.SaveAndRestart._capture_provider_cooldowns()] == [
        "openai_codex_oauth"
    ]
    manager._provider_cooldowns.clear()
    plan = {"provider_cooldowns": [_cooldown("kimi_code")]}
    assert module.SaveAndRestart.restore_provider_cooldowns(plan) == ["kimi_code"]
    assert manager.is_provider_cooling_down("kimi_code")


def test_cooldowns_are_restored_before_anything_resumes_at_boot():
    import inspect

    from backend.api import main as main_module

    source = inspect.getsource(main_module._application_lifespan)
    restore_at = source.index("save_and_restart.restore_provider_cooldowns(restart_plan)")
    assert source.index("save_and_restart.take_plan_at_boot()") < restore_at
    assert restore_at < source.index("await _restore_leanoj_session(")
    assert restore_at < source.index("schedule_restore(")


@pytest.mark.asyncio
async def test_only_a_users_request_resets(monkeypatch):
    calls: list[str] = []

    class _Fake:
        async def reset_provider_failure_memory(self, *, reason=""):
            calls.append(reason)

    from backend.shared import api_client_manager as acm

    monkeypatch.setattr(acm, "api_client_manager", _Fake())

    # Automatic callers (Save & Restart at boot, runtime limit) have no request mark.
    assert not await provider_failure_reset.reset_provider_failures_for_user_action("autonomous_start")

    handle = begin_user_request()
    try:
        assert await provider_failure_reset.reset_provider_failures_for_user_action("autonomous_start")
        from backend.api import autonomous_auto_resume

        token = autonomous_auto_resume._AUTO_START_GENERATION.set(1)
        try:
            assert not await provider_failure_reset.reset_provider_failures_for_user_action("autonomous_start")
        finally:
            autonomous_auto_resume._AUTO_START_GENERATION.reset(token)
    finally:
        end_user_request(handle)
    assert calls == ["autonomous_start"]


@pytest.mark.asyncio
async def test_a_task_spawned_during_a_request_is_not_the_user_afterwards():
    handle = begin_user_request()
    seen: list[bool] = []
    release = asyncio.Event()

    async def later():
        await release.wait()
        seen.append(in_user_request())

    task = asyncio.create_task(later())
    end_user_request(handle)
    release.set()
    await task
    assert seen == [False]


def test_http_requests_are_marked_as_the_users(monkeypatch):
    monkeypatch.setattr(middleware.system_config, "generic_mode", False)
    monkeypatch.setattr(middleware.system_config, "desktop_api_token", TOKEN)
    app = FastAPI()
    setup_middleware(app)

    @app.post("/api/auto-research/start")
    async def start():
        return {"user": in_user_request()}

    @app.get("/api/auto-research/status")
    async def status():
        return {"user": in_user_request()}

    client = TestClient(app)
    for method, path in (("post", "/api/auto-research/start"), ("get", "/api/auto-research/status")):
        response = getattr(client, method)(path, headers={DESKTOP_API_TOKEN_HEADER: TOKEN})
        assert response.status_code == 200
        assert response.json() == {"user": True}
    assert not in_user_request()


def test_stop_and_clear_reset_only_after_the_request_succeeds(monkeypatch):
    from fastapi import HTTPException

    calls: list[str] = []

    class _Fake:
        async def reset_provider_failure_memory(self, *, reason=""):
            calls.append(reason)

    from backend.shared import api_client_manager as acm

    monkeypatch.setattr(acm, "api_client_manager", _Fake())
    monkeypatch.setattr(middleware.system_config, "generic_mode", False)
    monkeypatch.setattr(middleware.system_config, "desktop_api_token", TOKEN)
    app = FastAPI()
    setup_middleware(app)

    @app.post("/api/auto-research/stop")
    async def stop():
        provider_failure_reset.defer_provider_failure_reset("autonomous_stop")
        # Nothing is cleared while the route (and the run stopping) is still going.
        assert calls == []
        return {"ok": True}

    @app.post("/api/proofs/check")
    async def refused():
        provider_failure_reset.defer_provider_failure_reset("proof_check_start")
        raise HTTPException(status_code=409, detail="refused")

    client = TestClient(app)
    headers = {DESKTOP_API_TOKEN_HEADER: TOKEN}
    assert client.post("/api/proofs/check", headers=headers).status_code == 409
    assert calls == []
    assert client.post("/api/auto-research/stop", headers=headers).status_code == 200
    assert calls == ["autonomous_stop"]
    # Outside a request (the runtime limit's Stop) nothing is deferred.
    assert not provider_failure_reset.defer_provider_failure_reset("autonomous_stop")


@pytest.mark.asyncio
async def test_a_wait_ended_by_the_user_reset_claims_no_recovery(manager):
    manager._provider_cooldowns["openai_codex_oauth"] = _cooldown("openai_codex_oauth", 3600)
    error = ProviderCooldownError(
        provider="openai_codex_oauth", provider_label="Codex",
        role_id="agg_sub1", model="gpt", resets_at=None, resets_in_seconds=3600,
    )
    waiter = asyncio.create_task(manager.wait_for_provider_cooldown(error, role_id="agg_sub1"))
    await asyncio.sleep(0.2)
    await manager.reset_provider_failure_memory(reason="test")
    await asyncio.wait_for(waiter, timeout=3)
    assert manager._provider_resume_pending == {}
