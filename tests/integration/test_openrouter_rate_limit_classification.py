"""OpenRouter rate-limit classification: free-tier routes, typed 429s, daily window, reset.

These run the real ``APIClientManager`` and real ``OpenRouterClient`` over a
scripted HTTP transport with a faked stop-aware sleep, a recording broadcaster
and a temporary data root. Every response shape, model and host is synthetic.
"""
from __future__ import annotations

import contextlib
import tempfile
import time
from typing import Any, Dict, List
from unittest import IsolatedAsyncioTestCase, mock

import pytest

import backend.shared.api_client_manager as api_manager_module
import backend.shared.free_model_manager as free_model_manager_module
from backend.api.routes import openrouter as openrouter_route
from backend.shared.api_client_manager import (
    APIClientManager,
    ProviderCooldownError,
    RetryableProviderError,
)
from backend.shared.config import system_config
from backend.shared.model_error_utils import (
    is_non_retryable_model_error,
    is_transient_model_call_error,
)
from backend.shared.models import ModelConfig
from backend.shared.openrouter_client import (
    FreeModelExhaustedError,
    OpenRouterClient,
    OpenRouterRateLimitedError,
    OpenRouterUsageLimitError,
    RateLimitError,
    _free_tier_daily_reset_at,
    is_openrouter_free_model,
)
from backend.shared.workflow_start_guard import WorkflowStartGuard
from tests.integration.test_provider_error_route_identity import (
    ALT_MODEL,
    ALT_MODEL_2,
    AUTO_SELECTOR_MODEL,
    FALLBACK_MODEL,
    FREE_MODEL_RATE_LIMIT_BODY,
    MODEL,
    NO_ENDPOINTS_BODY,
    ROLE,
    TASK,
    ScriptedOpenRouterTransport,
    _fake_completion_adapter,
    _response,
    _success,
)

PAID_MODEL = "vendor/test-paid"
PAID_RATE_LIMIT_BODY = {"error": {"code": 429, "message": "Rate limit exceeded for this key."}}
LM_STUDIO_RETRY = {
    "provider": "lm_studio",
    "provider_label": "LM Studio",
    "model": FALLBACK_MODEL,
    "retry_attempt": 1,
    "max_attempts": 3,
    "retry_after_seconds": 1.0,
    "reason": "transient_http_error",
    "error_summary": "HTTP 400 transient",
}


def _daily_limit_body(reset_ms: Any) -> Dict[str, Any]:
    """OpenRouter's account-wide daily free-model 429, shaped as it is reported."""
    return {
        "error": {
            "message": "Rate limit exceeded: free-models-per-day-high-balance. ",
            "code": 429,
            "metadata": {
                "headers": {
                    "X-RateLimit-Limit": "1000",
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_ms),
                },
                "limit_source": "openrouter_free_tier_daily",
                "remedy_hint": "Wait for the daily reset.",
            },
        },
        "user_id": "user_test",
    }


def _reset_ms(seconds_from_now: int) -> int:
    return (int(time.time()) + seconds_from_now) * 1000


class FreeTierDetectionTests(IsolatedAsyncioTestCase):
    def test_auto_selector_and_free_suffix_are_free_tier_routes(self) -> None:
        self.assertTrue(is_openrouter_free_model(AUTO_SELECTOR_MODEL))
        self.assertTrue(is_openrouter_free_model(" OpenRouter/Free "))
        self.assertTrue(is_openrouter_free_model(MODEL))
        self.assertFalse(is_openrouter_free_model(PAID_MODEL))
        self.assertFalse(is_openrouter_free_model("openrouter/auto"))

    def test_daily_reset_needs_the_daily_window_and_a_credible_reset(self) -> None:
        now = 1_800_000_000.0
        reset_ms = int(now + 3600) * 1000
        self.assertEqual(
            _free_tier_daily_reset_at(None, _daily_limit_body(reset_ms), "", now=now),
            int(now + 3600),
        )
        # The reset may also arrive as a response header, in epoch seconds.
        headers = mock.Mock(headers={"X-RateLimit-Reset": str(int(now + 60))})
        self.assertEqual(
            _free_tier_daily_reset_at(
                headers, {}, "Rate limit exceeded: free-models-per-day", now=now
            ),
            int(now + 60),
        )
        # A per-minute throttle, a past reset or a far-future reset is not a daily window.
        self.assertIsNone(
            _free_tier_daily_reset_at(None, FREE_MODEL_RATE_LIMIT_BODY, "free-models-per-min", now=now)
        )
        self.assertIsNone(
            _free_tier_daily_reset_at(None, _daily_limit_body(int(now - 5) * 1000), "", now=now)
        )
        self.assertIsNone(
            _free_tier_daily_reset_at(None, _daily_limit_body(int(now + 9 * 86400) * 1000), "", now=now)
        )
        self.assertIsNone(_free_tier_daily_reset_at(None, _daily_limit_body("soon"), "", now=now))

    def test_persistent_paid_rate_limit_is_typed_transient_not_semantic(self) -> None:
        error = OpenRouterRateLimitedError(model=PAID_MODEL, detail="Rate limit exceeded")
        self.assertNotIsInstance(error, ValueError)
        self.assertTrue(is_transient_model_call_error(error))
        self.assertFalse(is_non_retryable_model_error(error))


class OpenRouterRateLimitClassificationTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._data_dir = tempfile.TemporaryDirectory()
        self._stack = contextlib.ExitStack()
        enter = self._stack.enter_context
        enter(mock.patch.object(system_config, "data_dir", self._data_dir.name))
        enter(mock.patch.object(system_config, "generic_mode", False))
        enter(mock.patch.object(system_config, "agent_conversation_memory_enabled", False))
        enter(mock.patch.dict(OpenRouterClient._rate_limited_models, clear=True))
        enter(mock.patch.dict(OpenRouterClient._model_semaphores, clear=True))
        enter(mock.patch.object(OpenRouterClient, "_free_tier_resets_at", None))
        enter(mock.patch.object(
            free_model_manager_module.free_model_manager, "_account_credits_exhausted", False
        ))
        self.free_models = mock.Mock(
            looping_enabled=False,
            auto_selector_enabled=False,
            AUTO_SELECTOR_MODEL=AUTO_SELECTOR_MODEL,
        )
        self.free_models.is_account_exhausted.return_value = False
        enter(mock.patch.object(api_manager_module, "free_model_manager", self.free_models))
        guard = WorkflowStartGuard()
        with mock.patch("backend.shared.workflow_start_guard.sleep_inhibitor.acquire"):
            guard.commit("autonomous")
        enter(mock.patch.object(api_manager_module, "workflow_start_guard", guard))

        self.manager = APIClientManager()
        self.manager._autonomous_logger_callback = None
        self.broadcasts: List[tuple[str, Dict[str, Any]]] = []
        self.manager.set_broadcast_callback(self._record_broadcast)
        self.sleep = mock.AsyncMock(return_value=True)
        enter(mock.patch.object(self.manager, "_sleep_with_optional_stop", self.sleep))

        self.transport = ScriptedOpenRouterTransport()
        client = OpenRouterClient("test-key")
        client.client = self.transport.http_client()
        self.client = client
        self.manager._openrouter_client = client

    async def asyncTearDown(self) -> None:
        await self.client.close()
        self._stack.close()
        self._data_dir.cleanup()

    async def _record_broadcast(self, event: str, data: Dict[str, Any]) -> None:
        self.broadcasts.append((event, data))

    def _events(self, event_name: str) -> List[Dict[str, Any]]:
        return [data for event, data in self.broadcasts if event == event_name]

    def _configure_role(self, *, model: str = MODEL, fallback: str | None = None) -> None:
        self.manager.configure_role(
            ROLE,
            ModelConfig(
                provider="openrouter",
                model_id=model,
                openrouter_model_id=model,
                lm_studio_fallback_id=fallback,
                context_window=32000,
                max_output_tokens=4000,
            ),
        )

    async def _generate(self) -> Dict[str, Any]:
        return await self.manager.generate_completion(
            task_id=TASK,
            role_id=ROLE,
            model=MODEL,
            messages=[{"role": "user", "content": "hello"}],
        )

    async def _cooldown_error(self) -> ProviderCooldownError:
        with self.assertRaises(ProviderCooldownError) as raised:
            await self._generate()
        return raised.exception

    # --- 1. openrouter/free is a free-tier route ---------------------------------

    async def test_auto_selector_429_is_a_free_model_rate_limit_without_paid_retries(self) -> None:
        self.transport.script(AUTO_SELECTOR_MODEL, _response(429, json=FREE_MODEL_RATE_LIMIT_BODY))

        with self.assertRaises(RateLimitError):
            await self.client.generate_completion(
                model=AUTO_SELECTOR_MODEL,
                messages=[{"role": "user", "content": "hello"}],
            )

        self.assertEqual(self.transport.models, [AUTO_SELECTOR_MODEL])
        self.assertIn(AUTO_SELECTOR_MODEL, OpenRouterClient._rate_limited_models)

    # --- 2. auto-selector failures never escape untyped --------------------------

    async def test_auto_selector_no_endpoint_uses_lm_studio_fallback(self) -> None:
        self._configure_role(fallback=FALLBACK_MODEL)
        self.free_models.auto_selector_enabled = True
        self.transport.script(MODEL, _response(429, json=FREE_MODEL_RATE_LIMIT_BODY))
        self.transport.script(AUTO_SELECTOR_MODEL, _response(404, json=NO_ENDPOINTS_BODY))
        lm_studio = _fake_completion_adapter(LM_STUDIO_RETRY, content="fallback answer")

        with mock.patch.object(api_manager_module, "lm_studio_client", lm_studio):
            result = await self._generate()

        self.assertEqual(result["choices"][0]["message"]["content"], "fallback answer")
        self.assertEqual(self.transport.models, [MODEL, AUTO_SELECTOR_MODEL])

    async def test_auto_selector_no_endpoint_without_fallback_is_free_model_exhaustion(self) -> None:
        self._configure_role()
        self.free_models.auto_selector_enabled = True
        self.transport.script(MODEL, _response(429, json=FREE_MODEL_RATE_LIMIT_BODY))
        self.transport.script(AUTO_SELECTOR_MODEL, _response(404, json=NO_ENDPOINTS_BODY))

        with self.assertRaises(FreeModelExhaustedError) as raised:
            await self._generate()

        self.assertEqual(raised.exception.route_kind, "auto_selector")
        self.assertNotIn("No endpoints found", str(raised.exception))

    # --- 3. a persistent paid 429 is a retryable provider failure ----------------

    async def test_persistent_paid_429_becomes_retryable_provider_error(self) -> None:
        self._configure_role(model=PAID_MODEL)
        self.transport.script(PAID_MODEL, _response(429, json=PAID_RATE_LIMIT_BODY))

        with self.assertRaises(RetryableProviderError) as raised:
            await self._generate()

        error = raised.exception
        self.assertNotIsInstance(error, ValueError)
        self.assertIsInstance(error.__cause__, OpenRouterRateLimitedError)
        self.assertEqual(error.reason, "transient_provider_error")
        self.assertEqual(self.transport.models, [PAID_MODEL] * 3)
        # No free-tier machinery for a paid model.
        self.assertEqual(self._events("openrouter_rate_limit"), [])
        self.assertNotIn(PAID_MODEL, OpenRouterClient._rate_limited_models)

    async def test_persistent_paid_429_with_fallback_uses_lm_studio(self) -> None:
        self._configure_role(model=PAID_MODEL, fallback=FALLBACK_MODEL)
        self.transport.script(PAID_MODEL, _response(429, json=PAID_RATE_LIMIT_BODY))
        lm_studio = _fake_completion_adapter(LM_STUDIO_RETRY, content="fallback answer")

        with mock.patch.object(api_manager_module, "lm_studio_client", lm_studio):
            result = await self._generate()

        self.assertEqual(result["choices"][0]["message"]["content"], "fallback answer")

    # --- 4. the daily free-tier limit is one provider-wide timed cooldown ----------

    @pytest.mark.asserts_law("provider.exact_role_and_cooldown_scope")
    async def test_daily_free_limit_enters_provider_cooldown_without_rotation(self) -> None:
        self._configure_role()
        self.free_models.looping_enabled = True
        self.free_models.auto_selector_enabled = True
        self.free_models.get_alternative_free_model.side_effect = [ALT_MODEL, None]
        reset_ms = _reset_ms(3600)
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(reset_ms)))
        self.transport.script(ALT_MODEL, _success("must not be called"))
        self.transport.script(AUTO_SELECTOR_MODEL, _success("must not be called"))

        error = await self._cooldown_error()

        self.assertEqual(self.transport.models, [MODEL])
        self.assertEqual(error.provider, "openrouter")
        self.assertEqual(error.reason, "usage_limit_reached")
        self.assertEqual(error.resets_at, reset_ms // 1000)
        self.assertGreater(error.retry_after_seconds, 3000)
        self.assertEqual(OpenRouterClient._free_tier_resets_at, reset_ms // 1000)
        # Account-wide, so no per-model hour and no rotation probes.
        self.assertNotIn(MODEL, OpenRouterClient._rate_limited_models)
        self.free_models.mark_model_failed.assert_not_called()
        self.assertEqual(self._events("free_model_rotated"), [])
        self.assertTrue(self.manager.is_provider_cooling_down("openrouter"))
        limited = self._events("oauth_provider_usage_limited")
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["provider_label"], "OpenRouter free models")
        self.assertEqual(limited[0]["cooldown_until"], reset_ms // 1000)

        # Later free-tier calls (any free model) send no request until the reset.
        again = await self._cooldown_error()
        self.assertEqual(again.resets_at, reset_ms // 1000)
        self.assertEqual(self.transport.models, [MODEL])
        self.assertEqual(len(self._events("oauth_provider_usage_limited")), 1)

    async def test_daily_free_limit_cooldown_wait_is_stop_aware(self) -> None:
        self._configure_role()
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(_reset_ms(3600))))
        error = await self._cooldown_error()
        stops = iter([False, True])

        await self.manager.wait_for_retryable_provider_error(
            error,
            role_id=ROLE,
            should_stop=lambda: next(stops, True),
        )

        waits = [
            payload
            for payload in self._events("provider_retry_cooldown")
            if payload.get("reason") == "usage_limit_cooldown"
        ]
        self.assertEqual(len(waits), 1)
        self.assertEqual(waits[0]["provider"], "openrouter")
        self.assertLessEqual(waits[0]["retry_after_seconds"], 300)
        self.assertEqual(self.transport.models, [MODEL])

    async def test_daily_free_limit_with_fallback_uses_lm_studio_until_reset(self) -> None:
        self._configure_role(fallback=FALLBACK_MODEL)
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(_reset_ms(3600))))
        lm_studio = _fake_completion_adapter(LM_STUDIO_RETRY, content="fallback answer")

        with mock.patch.object(api_manager_module, "lm_studio_client", lm_studio):
            first = await self._generate()
            second = await self._generate()

        self.assertEqual(first["choices"][0]["message"]["content"], "fallback answer")
        self.assertEqual(second["choices"][0]["message"]["content"], "fallback answer")
        self.assertEqual(self.transport.models, [MODEL])
        limited = self._events("oauth_provider_usage_limited")
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["fallback_model"], FALLBACK_MODEL)

    async def test_daily_limit_hit_during_rotation_stops_rotation_and_cools_down(self) -> None:
        self._configure_role()
        self.free_models.looping_enabled = True
        self.free_models.auto_selector_enabled = True
        self.free_models.get_alternative_free_model.side_effect = [ALT_MODEL, ALT_MODEL_2, None]
        self.transport.script(MODEL, _response(429, json=FREE_MODEL_RATE_LIMIT_BODY))
        self.transport.script(ALT_MODEL, _response(429, json=_daily_limit_body(_reset_ms(600))))
        self.transport.script(ALT_MODEL_2, _success("must not be called"))
        self.transport.script(AUTO_SELECTOR_MODEL, _success("must not be called"))

        error = await self._cooldown_error()

        self.assertEqual(self.transport.models, [MODEL, ALT_MODEL])
        self.assertEqual(error.model, MODEL)
        self.assertEqual(self._events("free_model_auto_selector_used"), [])
        self.assertTrue(self.manager.is_provider_cooling_down("openrouter"))

    async def test_daily_window_without_credible_reset_keeps_per_model_cooldown(self) -> None:
        self._configure_role()
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(_reset_ms(-60))))

        with self.assertRaises(FreeModelExhaustedError):
            await self._generate()

        self.assertIn(MODEL, OpenRouterClient._rate_limited_models)
        self.assertIsNone(OpenRouterClient._free_tier_resets_at)
        self.assertFalse(self.manager.is_provider_cooling_down("openrouter"))

    async def test_free_tier_success_after_cooldown_confirms_resume_once(self) -> None:
        self._configure_role()
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(_reset_ms(3600))), _success())
        await self._cooldown_error()
        # The provider's reset passes.
        OpenRouterClient._free_tier_resets_at = int(time.time()) - 1
        self.manager._oauth_provider_cooldowns["openrouter"]["cooldown_until"] = int(time.time()) - 1

        await self._generate()
        await self._generate()

        resumed = self._events("provider_usage_limit_resumed")
        self.assertEqual(len(resumed), 1)
        self.assertEqual(resumed[0]["provider"], "openrouter")
        self.assertEqual(resumed[0]["role_id"], ROLE)

    # --- 5. "Retry OpenRouter" clears every free-model cooldown -------------------

    async def test_reset_exhaustion_route_clears_free_model_cooldowns(self) -> None:
        self._configure_role()
        self.transport.script(MODEL, _response(429, json=_daily_limit_body(_reset_ms(3600))), _success())
        await self._cooldown_error()
        OpenRouterClient._rate_limited_models[ALT_MODEL] = time.time()
        real_free_models = free_model_manager_module.free_model_manager
        self._stack.enter_context(mock.patch.dict(real_free_models._failed_models, clear=True))
        real_free_models._failed_models[ALT_MODEL] = time.time()

        with mock.patch.object(openrouter_route, "api_client_manager", self.manager), \
                mock.patch.object(openrouter_route, "resume_provider_pauses", return_value=0):
            response = await openrouter_route.reset_credit_exhaustion()

        self.assertTrue(response["success"])
        self.assertEqual(OpenRouterClient._rate_limited_models, {})
        self.assertIsNone(OpenRouterClient._free_tier_resets_at)
        self.assertEqual(real_free_models._failed_models, {})
        self.assertFalse(self.manager.is_provider_cooling_down("openrouter"))
        result = await self._generate()
        self.assertEqual(result["choices"][0]["message"]["content"], "recovered")
        self.assertEqual(self.transport.models, [MODEL, MODEL])
