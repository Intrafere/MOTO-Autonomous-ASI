"""Focused production tests: a context rejection reaches a shedding caller before any fallback.

A caller that can still shrink its prompt marks the call with
``_moto_context_shed_pending``; a provider context rejection then returns to
the caller instead of using the local fallback. The caller's smallest prompt
may use the fallback, for that call only, and the role stays on its provider.
These run the real ``APIClientManager`` with faked provider clients.
"""
from __future__ import annotations

import contextlib
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, mock

import httpx

import backend.shared.api_client_manager as api_manager_module
from backend.shared.api_client_manager import APIClientManager
from backend.shared.config import system_config
from backend.shared.models import ModelConfig
from backend.shared.openai_codex_client import OpenAICodexRequestError
from backend.shared.openrouter_client import OpenRouterClient
from backend.shared.provider_errors import ProviderContextLengthError
from backend.shared.xai_grok_client import XAIGrokRequestError

ROLE = "agg_sub1"
TASK = "agg_sub1_001"
FALLBACK = "local-test-fallback"
CONTEXT_MESSAGE = "context_length_exceeded: the prompt is longer than the model allows"


def _adapter(error: Exception) -> SimpleNamespace:
    return SimpleNamespace(
        generate_completion=mock.AsyncMock(side_effect=error),
        extract_routing_metadata=lambda _result: {},
    )


class ContextRejectionFallbackOrderTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._data_dir = tempfile.TemporaryDirectory()
        self._stack = contextlib.ExitStack()
        enter = self._stack.enter_context
        enter(mock.patch.object(system_config, "data_dir", self._data_dir.name))
        enter(mock.patch.object(system_config, "generic_mode", False))
        enter(mock.patch.object(system_config, "agent_conversation_memory_enabled", False))
        self.manager = APIClientManager()
        self.manager._autonomous_logger_callback = None
        enter(mock.patch.object(self.manager, "_broadcast", mock.AsyncMock()))
        self.lm_studio = SimpleNamespace(
            generate_completion=mock.AsyncMock(
                return_value={"choices": [{"message": {"content": "fallback answer"}}]}
            ),
            extract_routing_metadata=lambda _result: {},
        )
        enter(mock.patch.object(api_manager_module, "lm_studio_client", self.lm_studio))
        self._clients: list[OpenRouterClient] = []

    async def asyncTearDown(self) -> None:
        for client in self._clients:
            await client.close()
        self._stack.close()
        self._data_dir.cleanup()

    def _configure(self, provider: str, model: str) -> None:
        self.manager.configure_role(
            ROLE,
            ModelConfig(
                provider=provider,
                model_id=model,
                openrouter_model_id=model if provider == "openrouter" else None,
                lm_studio_fallback_id=FALLBACK,
                context_window=32000,
                max_output_tokens=4000,
            ),
        )

    async def _generate(self, model: str, **kwargs):
        return await self.manager.generate_completion(
            task_id=TASK,
            role_id=ROLE,
            model=model,
            messages=[{"role": "user", "content": "hello"}],
            **kwargs,
        )

    async def _assert_shed_first_then_call_only_fallback(self, provider: str, model: str) -> None:
        with self.assertRaises(ProviderContextLengthError):
            await self._generate(model, _moto_context_shed_pending=True)
        self.lm_studio.generate_completion.assert_not_awaited()

        result = await self._generate(model)
        self.assertEqual(result["choices"][0]["message"]["content"], "fallback answer")
        self.assertEqual(self.lm_studio.generate_completion.await_args.kwargs["model"], FALLBACK)
        self.assertNotIn("_moto_context_shed_pending", self.lm_studio.generate_completion.await_args.kwargs)
        # A too-large prompt belongs to that request; later calls try the provider again.
        self.assertEqual(self.manager.get_fallback_state(ROLE), provider)

    async def test_openrouter(self) -> None:
        def handle(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"code": 400, "message": CONTEXT_MESSAGE}})

        client = OpenRouterClient("test-key")
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self._clients.append(client)
        self.manager._openrouter_client = client
        self._configure("openrouter", "vendor/test-model")
        await self._assert_shed_first_then_call_only_fallback("openrouter", "vendor/test-model")

    async def test_openai_codex_typed_and_generic_errors(self) -> None:
        for error in (OpenAICodexRequestError(CONTEXT_MESSAGE), RuntimeError(CONTEXT_MESSAGE)):
            with self.subTest(error=type(error).__name__):
                self.lm_studio.generate_completion.reset_mock()
                self._configure("openai_codex_oauth", "gpt-test-codex")
                with mock.patch.object(api_manager_module, "openai_codex_client", _adapter(error)):
                    await self._assert_shed_first_then_call_only_fallback(
                        "openai_codex_oauth", "gpt-test-codex"
                    )

    async def test_xai_grok_typed_and_generic_errors(self) -> None:
        for error in (XAIGrokRequestError(CONTEXT_MESSAGE), RuntimeError(CONTEXT_MESSAGE)):
            with self.subTest(error=type(error).__name__):
                self.lm_studio.generate_completion.reset_mock()
                self._configure("xai_grok_oauth", "grok-test")
                with mock.patch.object(api_manager_module, "xai_grok_client", _adapter(error)):
                    await self._assert_shed_first_then_call_only_fallback("xai_grok_oauth", "grok-test")

    async def test_other_failures_still_move_the_role_to_the_fallback(self) -> None:
        self._configure("xai_grok_oauth", "grok-test")
        failure = XAIGrokRequestError("model not found")
        with mock.patch.object(api_manager_module, "xai_grok_client", _adapter(failure)):
            await self._generate("grok-test", _moto_context_shed_pending=True)
        self.assertEqual(self.manager.get_fallback_state(ROLE), "lm_studio")
