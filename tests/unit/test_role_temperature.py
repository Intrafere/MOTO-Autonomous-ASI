"""Per-role temperature: blank by default, spread only for duplicate copies of a model."""
import asyncio
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from backend.shared import openrouter_client as openrouter_client_module
from backend.shared.api_client_manager import APIClientManager
from backend.shared.models import ModelConfig, SubmitterConfig
from backend.shared.role_temperature import (
    UNIVERSAL_TEMPERATURE_ANCHOR,
    duplicate_variants,
    spread_temperature,
)
from backend.shared.subscription_providers.metadata import temperature_unsupported_reason
from backend.shared.subscription_providers.profile import ApiKeyProviderProfile


def test_spread_alternates_up_and_down_from_the_anchor():
    assert [spread_temperature(1.0, variant) for variant in range(5)] == [1.0, 1.1, 0.9, 1.2, 0.8]


def test_spread_goes_up_when_there_is_no_room_below():
    assert [spread_temperature(0.0, variant) for variant in range(1, 4)] == [0.1, 0.2, 0.3]
    assert [spread_temperature(0.1, variant) for variant in range(1, 4)] == [0.2, 0.0, 0.3]


def test_spread_never_exceeds_the_maximum():
    assert [spread_temperature(2.0, variant) for variant in range(1, 3)] == [1.9, 1.8]


def _submitter(submitter_id, model, provider="openrouter", host=None, temperature=None):
    return SubmitterConfig(
        submitter_id=submitter_id,
        provider=provider,
        model_id=model,
        openrouter_provider=host,
        temperature=temperature,
        context_window=1000,
        max_output_tokens=100,
    )


def test_only_later_copies_of_the_same_model_are_spread():
    configs = [
        _submitter(1, "a/model"),
        _submitter(2, "b/model"),
        _submitter(3, "a/model"),
        _submitter(4, "a/model"),
        _submitter(5, "a/model", host="OtherHost"),
        _submitter(6, "a/model", temperature=0.4),
    ]
    variants = duplicate_variants((config.submitter_id, config) for config in configs)
    assert variants == {1: 0, 2: 0, 3: 1, 4: 2, 5: 0, 6: 0}


def test_routes_that_reject_a_temperature_are_named():
    assert temperature_unsupported_reason("openai_codex_oauth")
    assert temperature_unsupported_reason("kimi_code")
    assert temperature_unsupported_reason("claude_api", "claude-opus-5-5")
    assert temperature_unsupported_reason("amazon_bedrock", "us.anthropic.claude-opus-5-5")
    assert temperature_unsupported_reason("amazon_bedrock", "openai.gpt-oss-120b") is None
    for provider in ("lm_studio", "openrouter", "vllm", "xai_grok_oauth", "sakana_fugu"):
        assert temperature_unsupported_reason(provider, "any-model") is None


def test_api_key_profiles_leave_a_blank_temperature_out():
    profile = ApiKeyProviderProfile.__new__(ApiKeyProviderProfile)
    payload = {}
    profile.apply_temperature(payload, None, model="m")
    assert payload == {}
    profile.apply_temperature(payload, 0.3, model="m")
    assert payload == {"temperature": 0.3}


@pytest.fixture
def openrouter_metadata():
    saved = dict(openrouter_client_module._SAMPLING_METADATA)
    saved_at = openrouter_client_module._SAMPLING_METADATA_LOADED_AT
    openrouter_client_module._SAMPLING_METADATA.clear()
    openrouter_client_module._record_sampling_metadata([
        {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
        {"id": "pub/no-default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": None}},
        {"id": "pub/fixed", "supported_parameters": ["max_tokens"]},
    ])
    openrouter_client_module._SAMPLING_METADATA_LOADED_AT = time.time()
    yield
    openrouter_client_module._SAMPLING_METADATA.clear()
    openrouter_client_module._SAMPLING_METADATA.update(saved)
    openrouter_client_module._SAMPLING_METADATA_LOADED_AT = saved_at


async def _resolve(manager, provider, model, role_temperature, variant):
    manager._openrouter_client = SimpleNamespace(ensure_sampling_metadata=mock.AsyncMock())
    return await manager._resolve_call_temperature(
        provider=provider,
        model=model,
        role_temperature=role_temperature,
        variant=variant,
    )


@pytest.mark.asyncio
async def test_first_copy_sends_the_role_setting_and_nothing_by_default(openrouter_metadata):
    manager = APIClientManager()
    assert await _resolve(manager, "lm_studio", "m", None, 0) is None
    assert await _resolve(manager, "lm_studio", "m", 0.4, 0) == 0.4
    assert await _resolve(manager, "openrouter", "pub/default", None, 0) is None


@pytest.mark.asyncio
async def test_copies_spread_from_the_published_default_then_one(openrouter_metadata):
    manager = APIClientManager()
    assert await _resolve(manager, "openrouter", "pub/default", None, 1) == 0.7
    assert await _resolve(manager, "openrouter", "pub/no-default", None, 2) == 0.9
    assert await _resolve(manager, "lm_studio", "m", None, 1) == UNIVERSAL_TEMPERATURE_ANCHOR + 0.1
    assert await _resolve(manager, "openrouter", "pub/default", 0.2, 2) == 0.1


@pytest.mark.asyncio
async def test_routes_without_temperature_never_get_one(openrouter_metadata):
    manager = APIClientManager()
    assert await _resolve(manager, "openrouter", "pub/fixed", None, 1) is None
    assert await _resolve(manager, "openai_codex_oauth", "gpt", 0.5, 0) is None
    assert await _resolve(manager, "claude_api", "claude-opus-5-5", None, 3) is None


@pytest.mark.asyncio
async def test_supercharge_keeps_every_step_at_the_call_temperature():
    manager = APIClientManager()
    role_config = ModelConfig(
        model_id="m",
        context_window=64000,
        max_output_tokens=100,
        supercharge_enabled=True,
        supercharge_acceptance_depth=3,
    )
    manager.configure_role("aggregator_validator", role_config)
    variants = []

    async def fake_once(**kwargs):
        task_id = kwargs["task_id"]
        variants.append((task_id, kwargs.get("temperature_variant", 0)))
        if "_supercharge_validation_" in task_id:
            content = '{"decision": "accept", "reasoning": "ok"}'
        else:
            content = f"answer {len(variants)}"
        return {"choices": [{"message": {"content": content}}]}

    with mock.patch.object(manager, "_generate_completion_once", side_effect=fake_once), \
            mock.patch.object(manager, "_determine_boost_mode", return_value=None):
        await manager._generate_supercharged_completion(
            task_id="agg_val_001",
            role_id="aggregator_validator",
            model="m",
            messages=[{"role": "user", "content": "q"}],
            role_config=role_config,
            temperature_variant=2,
            max_tokens=100,
        )

    steps = [variant for task, variant in variants if "_supercharge_step_" in task]
    assert steps == [2, 2, 2]
    # The validator decisions send the validator's own temperature, never a spread copy.
    validations = [variant for task, variant in variants if "_supercharge_validation_" in task]
    assert validations == [0, 0, 0]


def test_role_configs_default_to_no_temperature():
    config = ModelConfig(model_id="m", context_window=1000, max_output_tokens=100)
    assert config.temperature is None
    with pytest.raises(ValueError):
        ModelConfig(model_id="m", context_window=1000, max_output_tokens=100, temperature=2.5)


@pytest.fixture
def fresh_metadata_state():
    """Reset the shared OpenRouter metadata load state around a test."""
    module = openrouter_client_module
    saved = (
        dict(module._SAMPLING_METADATA),
        module._SAMPLING_METADATA_LOADED_AT,
        module._SAMPLING_METADATA_FAILED_AT,
        module._SAMPLING_METADATA_FETCH,
    )
    module._SAMPLING_METADATA.clear()
    module._SAMPLING_METADATA_LOADED_AT = 0.0
    module._SAMPLING_METADATA_FAILED_AT = 0.0
    module._SAMPLING_METADATA_FETCH = None
    yield module
    fetch = module._SAMPLING_METADATA_FETCH
    if fetch is not None and not fetch.done():
        fetch.cancel()
    module._SAMPLING_METADATA.clear()
    module._SAMPLING_METADATA.update(saved[0])
    (
        module._SAMPLING_METADATA_LOADED_AT,
        module._SAMPLING_METADATA_FAILED_AT,
        module._SAMPLING_METADATA_FETCH,
    ) = saved[1:]


def _metadata_client(get):
    client = openrouter_client_module.OpenRouterClient.__new__(openrouter_client_module.OpenRouterClient)
    client.api_key = "sk-test"
    client.client = SimpleNamespace(get=get)
    return client


@pytest.mark.asyncio
async def test_a_failed_metadata_load_is_not_retried_on_every_call(fresh_metadata_state):
    get = mock.AsyncMock(side_effect=RuntimeError("models endpoint down"))
    client = _metadata_client(get)
    await client.ensure_sampling_metadata()
    await client.ensure_sampling_metadata()
    assert get.await_count == 1
    assert get.await_args.kwargs["timeout"] is not None


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_metadata_load(fresh_metadata_state):
    release = asyncio.Event()

    async def slow_get(*args, **kwargs):
        await release.wait()
        response = mock.Mock()
        response.raise_for_status = mock.Mock()
        response.json = mock.Mock(return_value={"data": [
            {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
        ]})
        return response

    get = mock.AsyncMock(side_effect=slow_get)
    client = _metadata_client(get)
    waiters = [asyncio.create_task(client.ensure_sampling_metadata()) for _ in range(5)]
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(*waiters)
    assert get.await_count == 1
    assert openrouter_client_module.openrouter_sampling_metadata("pub/default") == (True, 0.6)


def _models_response(models):
    response = mock.Mock()
    response.raise_for_status = mock.Mock()
    response.json = mock.Mock(return_value={"data": models})
    return response


_MALFORMED_CATALOG = [
    {"id": "pub/before", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
    {"id": "pub/list-defaults", "supported_parameters": "temperature", "default_parameters": ["x"]},
    {"id": "pub/string-defaults", "supported_parameters": {"temperature": True}, "default_parameters": "abc"},
    {"id": "pub/after", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.4}},
]


def test_a_malformed_catalog_entry_does_not_stop_the_rest_being_recorded(fresh_metadata_state):
    assert openrouter_client_module._record_sampling_metadata(_MALFORMED_CATALOG) is True
    metadata = openrouter_client_module.openrouter_sampling_metadata
    assert metadata("pub/before") == (True, 0.6)
    assert metadata("pub/list-defaults") == (None, None)
    assert metadata("pub/string-defaults") == (None, None)
    assert metadata("pub/after") == (True, 0.4)
    assert openrouter_client_module._record_sampling_metadata("not a list") is False


@pytest.mark.asyncio
async def test_a_malformed_catalog_entry_does_not_empty_the_model_list(fresh_metadata_state):
    client = _metadata_client(mock.AsyncMock(return_value=_models_response(_MALFORMED_CATALOG)))
    models = await client.list_models(raise_on_error=True)
    assert [model["id"] for model in models] == [
        "pub/after", "pub/before", "pub/list-defaults", "pub/string-defaults",
    ]
    assert openrouter_client_module.openrouter_sampling_metadata("pub/after") == (True, 0.4)


@pytest.mark.asyncio
async def test_a_slow_metadata_load_never_holds_up_a_call_past_the_timeout(fresh_metadata_state, monkeypatch):
    monkeypatch.setattr(openrouter_client_module, "SAMPLING_METADATA_TIMEOUT_SECONDS", 0.05)
    release = asyncio.Event()

    async def slow_get(*args, **kwargs):
        await release.wait()
        return _models_response([
            {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
        ])

    get = mock.AsyncMock(side_effect=slow_get)
    client = _metadata_client(get)
    await asyncio.wait_for(client.ensure_sampling_metadata(), 1.0)
    fetch = openrouter_client_module._SAMPLING_METADATA_FETCH
    assert fetch is not None and not fetch.done()
    # The timeout counts from the load's start, so later callers do not wait again.
    started = time.monotonic()
    await client.ensure_sampling_metadata()
    assert time.monotonic() - started < 0.04
    assert get.await_count == 1
    release.set()
    await fetch
    assert openrouter_client_module.openrouter_sampling_metadata("pub/default") == (True, 0.6)


@pytest.mark.asyncio
async def test_stale_cached_metadata_is_refreshed_in_the_background(fresh_metadata_state):
    module = fresh_metadata_state
    module._record_sampling_metadata([
        {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
    ])
    module._SAMPLING_METADATA_LOADED_AT = time.time() - module.SAMPLING_METADATA_MAX_AGE_SECONDS - 1
    release = asyncio.Event()

    async def slow_get(*args, **kwargs):
        await release.wait()
        return _models_response([
            {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.8}},
        ])

    client = _metadata_client(mock.AsyncMock(side_effect=slow_get))
    await asyncio.wait_for(client.ensure_sampling_metadata(), 0.5)
    assert module.openrouter_sampling_metadata("pub/default") == (True, 0.6)
    fetch = module._SAMPLING_METADATA_FETCH
    assert fetch is not None and not fetch.done()
    release.set()
    await fetch
    assert module.openrouter_sampling_metadata("pub/default") == (True, 0.8)


@pytest.mark.asyncio
async def test_a_metadata_load_that_never_finishes_is_abandoned_as_failed(fresh_metadata_state, monkeypatch):
    module = fresh_metadata_state
    monkeypatch.setattr(module, "SAMPLING_METADATA_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(module, "SAMPLING_METADATA_LOAD_LIMIT_SECONDS", 0.05)
    cancelled = asyncio.Event()

    async def endless_get(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    client = _metadata_client(mock.AsyncMock(side_effect=endless_get))
    await client.ensure_sampling_metadata()
    await asyncio.wait_for(module._SAMPLING_METADATA_FETCH, 1.0)
    assert cancelled.is_set()
    assert module._SAMPLING_METADATA_FAILED_AT > 0


@pytest.mark.asyncio
async def test_a_set_temperature_is_dropped_for_models_that_reject_one(openrouter_metadata):
    manager = APIClientManager()
    ensure = mock.AsyncMock()
    manager._openrouter_client = SimpleNamespace(ensure_sampling_metadata=ensure)
    resolved = await manager._resolve_call_temperature(
        provider="openrouter",
        model="pub/fixed",
        role_temperature=0.7,
        variant=0,
    )
    assert resolved is None
    ensure.assert_awaited()


@pytest.mark.asyncio
async def test_local_fallback_gets_its_own_temperature_not_the_cloud_route():
    manager = APIClientManager()
    manager.configure_role(
        "agg_sub3",
        ModelConfig(
            provider="openai_codex_oauth",
            model_id="gpt-5.5",
            lm_studio_fallback_id="local-model",
            context_window=128000,
            max_output_tokens=8192,
        ),
    )
    manager._role_fallback_state["agg_sub3"] = "lm_studio"
    local = mock.AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    with mock.patch("backend.shared.api_client_manager.lm_studio_client.generate_completion", new=local):
        await manager._generate_completion_once(
            task_id="agg_sub3_001",
            role_id="agg_sub3",
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hello"}],
            temperature_variant=2,
        )
    assert local.await_args.kwargs["model"] == "local-model"
    assert local.await_args.kwargs["temperature"] == 0.9


@pytest.mark.asyncio
async def test_free_model_rotation_resolves_the_temperature_for_the_rotated_model(openrouter_metadata):
    manager = APIClientManager()
    sent = mock.AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    manager._openrouter_client = SimpleNamespace(
        generate_completion=sent,
        ensure_sampling_metadata=mock.AsyncMock(),
    )
    from backend.shared import api_client_manager as api_manager_module

    with mock.patch.object(api_manager_module.free_model_manager, "looping_enabled", True), \
            mock.patch.object(api_manager_module.free_model_manager, "auto_selector_enabled", False), \
            mock.patch.object(
                api_manager_module.free_model_manager,
                "get_alternative_free_model",
                side_effect=["pub/default", None],
            ):
        await manager._try_free_model_rotation(
            task_id="agg_sub2_001",
            role_id="submitter",
            original_model="pub/fixed",
            configured_model="pub/fixed",
            configured_provider="openrouter",
            messages=[{"role": "user", "content": "hello"}],
            role_temperature=None,
            temperature_variant=1,
            max_tokens=10,
            response_format=None,
        )
    assert sent.await_args.kwargs["model"] == "pub/default"
    assert sent.await_args.kwargs["temperature"] == 0.7


def test_a_disabled_submitter_lane_no_longer_counts_as_a_copy():
    from backend.aggregator.core.coordinator import Coordinator

    coordinator = Coordinator()
    coordinator.submitter_configs = [_submitter(1, "a/model"), _submitter(2, "a/model"), _submitter(3, "a/model")]
    assert [coordinator.submitter_temperature_variant(i) for i in (1, 2, 3)] == [0, 1, 2]
    coordinator.disabled_submitter_ids.add(1)
    assert [coordinator.submitter_temperature_variant(i) for i in (2, 3)] == [0, 1]


def test_blank_temperature_keeps_route_fingerprints_from_before_roles_had_one():
    from backend.autonomous.core.proof_competition import fingerprint

    before = {"provider": "openrouter", "model_id": "m", "context_window": 1000}
    assert fingerprint({**before, "temperature": None}) == fingerprint(before)
    assert fingerprint({**before, "temperature": 0.4}) != fingerprint(before)


@pytest.mark.asyncio
async def test_lm_studio_payload_leaves_a_blank_temperature_out():
    from backend.shared.lm_studio_client import LMStudioClient

    client = LMStudioClient()
    response = mock.Mock()
    response.raise_for_status = mock.Mock()
    response.json = mock.Mock(return_value={"choices": [{"message": {"content": "ok"}}]})
    post = mock.AsyncMock(return_value=response)
    client.client = SimpleNamespace(post=post)
    for temperature, expected in ((None, False), (0.4, True)):
        await client.generate_completion(
            model="local-model",
            messages=[{"role": "user", "content": "hi"}],
            temperature=temperature,
            max_tokens=10,
            skip_semaphore=True,
        )
        payload = post.await_args.kwargs["json"]
        assert ("temperature" in payload) is expected
        if expected:
            assert payload["temperature"] == 0.4


def test_boost_temperature_survives_a_restart(tmp_path, monkeypatch):
    from backend.shared.boost_manager import BoostManager
    from backend.shared.models import BoostConfig

    monkeypatch.setattr(BoostManager, "_get_state_file", staticmethod(lambda: str(tmp_path / "boost_state.json")))

    def fresh_manager():
        manager = object.__new__(BoostManager)
        manager.boost_config = None
        manager.boosted_task_ids = set()
        manager.boost_next_count = 0
        manager.boosted_categories = set()
        manager.boost_always_prefer = False
        return manager

    saved = fresh_manager()
    saved.boost_config = BoostConfig(
        enabled=True,
        boost_model_id="pub/default",
        boost_temperature=0.3,
        boost_context_window=1000,
        boost_max_output_tokens=100,
    )
    saved._save_state()
    restored = fresh_manager()
    restored._load_state()
    assert restored.boost_config.boost_temperature == 0.3
