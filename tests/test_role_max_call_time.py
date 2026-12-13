"""Focused production tests for the optional per-role Max call time.

A role call that runs past its Max call time is stopped and raised as a
retryable provider failure; off (None) never wraps the call; a user Stop
(outer cancellation) still propagates unchanged. These run the real
``APIClientManager`` with the routed completion faked.
"""
from __future__ import annotations

import asyncio
import contextlib
import tempfile
from unittest import IsolatedAsyncioTestCase, mock

import pytest
from pydantic import ValidationError

from backend.shared.api_client_manager import APIClientManager, RetryableProviderError
from backend.shared.config import system_config
from backend.shared.models import (
    AggregatorStartRequest,
    AutonomousResearchStartRequest,
    CompilerStartRequest,
    LeanOJRoleConfig,
    ModelConfig,
    ProofRoleConfigSnapshot,
    ProofRoleRuntimeConfig,
    ProofRuntimeConfigSnapshot,
    SubmitterConfig,
)
from backend.shared.role_temperature import without_blank_temperature
from backend.shared.translation.settings import TranslationRoleConfig

ROLE = "agg_sub1"
TASK = "agg_sub1_001"
ANSWER = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}


def _config(**update) -> ModelConfig:
    base = ModelConfig(
        provider="openrouter",
        model_id="vendor/model",
        context_window=8000,
        max_output_tokens=1000,
    )
    # model_copy skips validation so tests can use sub-minute limits.
    return base.model_copy(update=update)


class RoleMaxCallTimeTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._data_dir = tempfile.TemporaryDirectory()
        self._stack = contextlib.ExitStack()
        enter = self._stack.enter_context
        enter(mock.patch.object(system_config, "data_dir", self._data_dir.name))
        enter(mock.patch.object(system_config, "generic_mode", False))
        self.manager = APIClientManager()
        self.manager._autonomous_logger_callback = None
        enter(mock.patch.object(self.manager, "_broadcast", mock.AsyncMock()))
        enter(mock.patch.object(self.manager, "_schedule_token_measurement", mock.Mock()))

    async def asyncTearDown(self) -> None:
        self._stack.close()
        self._data_dir.cleanup()

    async def _call(self):
        return await self.manager._generate_completion_once(
            task_id=TASK,
            role_id=ROLE,
            model="vendor/model",
            messages=[{"role": "user", "content": "hi"}],
        )

    async def test_call_past_limit_raises_retryable_error(self) -> None:
        self.manager._role_model_configs[ROLE] = _config(max_call_seconds=0.05)

        async def slow(**_kwargs):
            await asyncio.sleep(5)
            return ANSWER

        with mock.patch.object(self.manager, "_complete_with_auto_effort_step_down", side_effect=slow):
            with self.assertRaises(RetryableProviderError) as caught:
                await self._call()
        error = caught.exception
        self.assertEqual(error.reason, "max_call_time_exceeded")
        self.assertEqual(error.role_id, ROLE)
        self.assertEqual(error.task_id, TASK)
        self.assertEqual(error.configured_provider, "openrouter")
        self.assertEqual(error.configured_model, "vendor/model")
        self.assertIn("Max call time", str(error))
        self.assertIn("billed", str(error))
        # Route identity stays in structured fields, never in the message.
        self.assertNotIn("vendor/model", str(error))
        self.assertNotIn("OpenRouter", str(error))

    async def test_off_awaits_call_without_wrapper(self) -> None:
        self.manager._role_model_configs[ROLE] = _config()
        with mock.patch.object(
            self.manager, "_complete_with_auto_effort_step_down", mock.AsyncMock(return_value=ANSWER)
        ), mock.patch("backend.shared.api_client_manager.asyncio.wait_for") as wait_for:
            self.assertEqual(await self._call(), ANSWER)
        wait_for.assert_not_called()

    async def test_call_within_limit_returns_answer(self) -> None:
        self.manager._role_model_configs[ROLE] = _config(max_call_seconds=5)
        with mock.patch.object(
            self.manager, "_complete_with_auto_effort_step_down", mock.AsyncMock(return_value=ANSWER)
        ):
            self.assertEqual(await self._call(), ANSWER)

    async def test_timeout_raised_by_the_call_itself_is_not_max_call_time(self) -> None:
        self.manager._role_model_configs[ROLE] = _config(max_call_seconds=5)
        with mock.patch.object(
            self.manager,
            "_complete_with_auto_effort_step_down",
            mock.AsyncMock(side_effect=asyncio.TimeoutError()),
        ):
            with self.assertRaises(asyncio.TimeoutError):
                await self._call()

    async def test_outer_cancellation_propagates_unchanged(self) -> None:
        self.manager._role_model_configs[ROLE] = _config(max_call_seconds=60)
        started = asyncio.Event()

        async def slow(**_kwargs):
            started.set()
            await asyncio.sleep(30)
            return ANSWER

        with mock.patch.object(self.manager, "_complete_with_auto_effort_step_down", side_effect=slow):
            task = asyncio.create_task(self._call())
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


def test_request_models_round_trip_max_call_seconds() -> None:
    submitter = SubmitterConfig(submitter_id=1, model_id="m", max_call_seconds=600)
    assert SubmitterConfig.model_validate(submitter.model_dump()).max_call_seconds == 600
    for model, fields in (
        (AggregatorStartRequest, ("validator_max_call_seconds", "assistant_max_call_seconds")),
        (CompilerStartRequest, (
            "validator_max_call_seconds", "writer_max_call_seconds",
            "high_param_max_call_seconds", "critique_submitter_max_call_seconds",
            "assistant_max_call_seconds",
        )),
        (AutonomousResearchStartRequest, (
            "validator_max_call_seconds", "writer_max_call_seconds",
            "high_param_max_call_seconds", "critique_submitter_max_call_seconds",
            "assistant_max_call_seconds",
        )),
    ):
        for field in fields:
            assert model.model_fields[field].default is None
    assert ModelConfig(model_id="m", max_call_seconds=60).max_call_seconds == 60
    assert LeanOJRoleConfig.model_fields["max_call_seconds"].default is None
    assert TranslationRoleConfig.model_fields["max_call_seconds"].default is None
    with pytest.raises(ValidationError):
        ModelConfig(model_id="m", max_call_seconds=59)
    with pytest.raises(ValidationError):
        ModelConfig(model_id="m", max_call_seconds=86401)


def test_competition_route_accepts_field_and_still_forbids_unknown() -> None:
    route = ProofRoleRuntimeConfig(
        provider="openrouter", model_id="m", context_window=8000, max_output_tokens=1000,
        max_call_seconds=900,
    )
    assert route.max_call_seconds == 900
    with pytest.raises(ValidationError):
        ProofRoleRuntimeConfig(
            provider="openrouter", model_id="m", context_window=8000, max_output_tokens=1000,
            unknown_field=1,
        )


def test_saved_snapshot_without_field_still_validates() -> None:
    saved = {
        "brainstorm": {"provider": "openrouter", "model_id": "m", "temperature": None},
        "paper": {"provider": "openrouter", "model_id": "m"},
        "validator": {"provider": "openrouter", "model_id": "v"},
    }
    snapshot = ProofRuntimeConfigSnapshot.model_validate(saved)
    assert snapshot.paper.max_call_seconds is None
    assert ProofRoleConfigSnapshot().max_call_seconds is None


def test_route_fingerprint_ignores_max_call_time() -> None:
    route = {"provider": "openrouter", "model_id": "m", "temperature": None}
    assert without_blank_temperature({**route, "max_call_seconds": None}) == {
        "provider": "openrouter", "model_id": "m",
    }
    assert without_blank_temperature({**route, "max_call_seconds": 600}) == {
        "provider": "openrouter", "model_id": "m",
    }


def test_translation_role_passes_limit_to_model_config() -> None:
    role = TranslationRoleConfig.model_validate({
        "provider": "openrouter", "model_id": "m", "context_window": 8000,
        "max_output_tokens": 1000, "max_call_seconds": 120,
    })
    assert role.to_model_config().max_call_seconds == 120
