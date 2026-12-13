"""Per-role temperature through the router: Boost, local-server fallback, auto-selector."""
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from backend.shared import api_client_manager as api_manager_module
from backend.shared import openrouter_client as openrouter_client_module
from backend.shared.api_client_manager import APIClientManager
from backend.shared.config import rag_config
from backend.shared.models import BoostConfig, ModelConfig

_OK = {"choices": [{"message": {"content": "ok"}}]}


@pytest.fixture
def openrouter_metadata():
    module = openrouter_client_module
    saved = (dict(module._SAMPLING_METADATA), module._SAMPLING_METADATA_LOADED_AT)
    module._SAMPLING_METADATA.clear()
    module._record_sampling_metadata([
        {"id": "pub/default", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.6}},
        {"id": "pub/fixed", "supported_parameters": ["max_tokens"]},
        {"id": "openrouter/free", "supported_parameters": ["temperature"], "default_parameters": {"temperature": 0.8}},
    ])
    module._SAMPLING_METADATA_LOADED_AT = time.time()
    yield
    module._SAMPLING_METADATA.clear()
    module._SAMPLING_METADATA.update(saved[0])
    module._SAMPLING_METADATA_LOADED_AT = saved[1]


class FakeOpenRouterClient:
    """Stands in for OpenRouterClient; records every instance the router builds."""

    instances = []

    def __init__(self, api_key):
        self.api_key = api_key
        self.generate_completion = mock.AsyncMock(return_value=dict(_OK))
        self.ensure_sampling_metadata = mock.AsyncMock()
        self.close = mock.AsyncMock()
        FakeOpenRouterClient.instances.append(self)


@pytest.fixture
def fake_openrouter(monkeypatch):
    FakeOpenRouterClient.instances = []
    monkeypatch.setattr(api_manager_module, "OpenRouterClient", FakeOpenRouterClient)
    monkeypatch.setattr(rag_config, "openrouter_api_key", "")
    monkeypatch.setattr(api_manager_module.boost_logger, "log_boost_call", mock.AsyncMock())
    return FakeOpenRouterClient


def _boost(model="pub/default", temperature=None):
    return BoostConfig(
        enabled=True,
        openrouter_api_key="sk-boost",
        boost_model_id=model,
        boost_temperature=temperature,
        boost_context_window=1000,
        boost_max_output_tokens=100,
    )


def _boost_clients(instances):
    return [client for client in instances if client.generate_completion.await_count]


async def _boosted_call(manager, variant):
    await manager._generate_completion_once(
        task_id="agg_sub1_001",
        role_id="agg_sub1",
        model="local-model",
        messages=[{"role": "user", "content": "hello"}],
        temperature_variant=variant,
        max_tokens=50,
        _moto_force_boost_mode="always_prefer",
    )


def _manager_with_role(temperature=0.3):
    manager = APIClientManager()
    manager.configure_role(
        "agg_sub1",
        ModelConfig(
            provider="lm_studio",
            model_id="local-model",
            temperature=temperature,
            context_window=1000,
            max_output_tokens=100,
        ),
    )
    return manager


@pytest.mark.asyncio
async def test_a_boosted_call_sends_the_boost_temperature_not_the_role_one(openrouter_metadata, fake_openrouter):
    manager = _manager_with_role(temperature=0.3)
    with mock.patch.object(api_manager_module.boost_manager, "boost_config", _boost(temperature=None)):
        await _boosted_call(manager, 0)
        await _boosted_call(manager, 1)
    sent = [client.generate_completion.await_args.kwargs for client in _boost_clients(fake_openrouter.instances)]
    assert [call["model"] for call in sent] == ["pub/default", "pub/default"]
    # Blank boost_temperature sends none; a copy spreads from the boost model's published default.
    assert [call["temperature"] for call in sent] == [None, 0.7]


@pytest.mark.asyncio
async def test_a_boost_model_that_rejects_a_temperature_gets_none(openrouter_metadata, fake_openrouter):
    manager = _manager_with_role(temperature=0.3)
    with mock.patch.object(api_manager_module.boost_manager, "boost_config", _boost("pub/fixed", 0.5)):
        await _boosted_call(manager, 0)
        await _boosted_call(manager, 2)
    sent = [client.generate_completion.await_args.kwargs for client in _boost_clients(fake_openrouter.instances)]
    assert [call["temperature"] for call in sent] == [None, None]


@pytest.mark.asyncio
async def test_boosted_supercharge_sends_the_boost_temperature_on_every_call(openrouter_metadata, fake_openrouter):
    manager = _manager_with_role(temperature=1.5)
    role_config = manager._role_model_configs["agg_sub1"].model_copy(
        update={"supercharge_enabled": True, "supercharge_acceptance_depth": 3}
    )

    async def boosted_reply(**kwargs):
        prompt = str(kwargs["messages"][-1]["content"])
        if prompt.startswith("SUPERCHARGE ANSWER VALIDATION"):
            # No Validator is configured for this role, so its own route decides.
            return {"choices": [{"message": {"content": '{"decision": "accept", "reasoning": "ok"}'}}]}
        return dict(_OK)

    original_init = FakeOpenRouterClient.__init__

    def scripted_init(self, api_key):
        original_init(self, api_key)
        self.generate_completion = mock.AsyncMock(side_effect=boosted_reply)

    with mock.patch.object(FakeOpenRouterClient, "__init__", scripted_init), \
            mock.patch.object(api_manager_module.boost_manager, "boost_config", _boost(temperature=0.5)), \
            mock.patch.object(manager, "_determine_boost_mode", return_value="always_prefer"):
        await manager._generate_supercharged_completion(
            task_id="agg_sub1_001",
            role_id="agg_sub1",
            model="local-model",
            messages=[{"role": "user", "content": "q"}],
            role_config=role_config,
            max_tokens=50,
        )
    sent = [client.generate_completion.await_args.kwargs for client in _boost_clients(fake_openrouter.instances)]
    role_calls = [
        call for call in sent
        if not str(call["messages"][-1]["content"]).startswith("SUPERCHARGE ANSWER VALIDATION")
    ]
    # Three accepted steps and three decisions, all on the Boost route at its own temperature.
    assert len(role_calls) == 3
    assert len(sent) == 6
    assert [call["temperature"] for call in sent] == [0.5] * 6


@pytest.mark.asyncio
async def test_the_metadata_load_never_runs_on_the_temporary_boost_client(fake_openrouter):
    manager = _manager_with_role(temperature=0.3)
    with mock.patch.object(api_manager_module.boost_manager, "boost_config", _boost(temperature=0.5)):
        await _boosted_call(manager, 1)
        await _boosted_call(manager, 1)
    boost_clients = _boost_clients(fake_openrouter.instances)
    assert len(boost_clients) == 2
    for client in boost_clients:
        client.ensure_sampling_metadata.assert_not_awaited()
        client.close.assert_awaited_once()
    metadata_client = manager._sampling_metadata_client
    assert metadata_client is not None and metadata_client not in boost_clients
    assert metadata_client.api_key == "sk-boost"
    assert metadata_client.ensure_sampling_metadata.await_count == 2
    metadata_client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_metadata_only_client_follows_a_new_boost_key(fake_openrouter, monkeypatch):
    manager = APIClientManager()

    async def resolve(key):
        return await manager._resolve_call_temperature(
            provider="openrouter", model="pub/any", role_temperature=None, variant=1,
            openrouter_api_key=key,
        )

    await resolve("sk-one")
    first = manager._sampling_metadata_client
    await resolve("sk-one")
    assert manager._sampling_metadata_client is first
    # A load still running on the old client keeps it in use.
    monkeypatch.setattr(api_manager_module, "sampling_metadata_load_in_flight", lambda: True)
    await resolve("sk-two")
    assert manager._sampling_metadata_client is first
    monkeypatch.setattr(api_manager_module, "sampling_metadata_load_in_flight", lambda: False)
    await resolve("sk-two")
    second = manager._sampling_metadata_client
    assert second is not first and second.api_key == "sk-two"
    first.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_global_client_is_preferred_for_the_metadata_load(fake_openrouter):
    manager = APIClientManager()
    global_client = SimpleNamespace(ensure_sampling_metadata=mock.AsyncMock())
    manager._openrouter_client = global_client
    await manager._resolve_call_temperature(
        provider="openrouter", model="pub/any", role_temperature=None, variant=1,
        openrouter_api_key="sk-boost",
    )
    global_client.ensure_sampling_metadata.assert_awaited_once()
    assert manager._sampling_metadata_client is None


@pytest.mark.asyncio
async def test_a_vllm_local_fallback_gets_the_role_temperature_resolved_again():
    manager = APIClientManager()
    manager.configure_role(
        "agg_sub3",
        ModelConfig(
            provider="openai_codex_oauth",
            model_id="gpt-5.5",
            lm_studio_fallback_id="vllm::qwen",
            temperature=0.4,
            context_window=128000,
            max_output_tokens=8192,
        ),
    )
    manager._role_fallback_state["agg_sub3"] = "lm_studio"
    local_client = object()
    local = mock.AsyncMock(return_value=dict(_OK))
    with mock.patch.object(api_manager_module.system_config, "generic_mode", False), \
            mock.patch.object(
                api_manager_module,
                "get_api_key_subscription_client",
                side_effect=lambda provider: local_client if provider == "vllm" else None,
            ), \
            mock.patch.object(manager, "_complete_with_local_server_fallback", new=local):
        await manager._generate_completion_once(
            task_id="agg_sub3_001",
            role_id="agg_sub3",
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hello"}],
            temperature_variant=1,
        )
    assert local.await_args.args[0] is local_client
    assert local.await_args.kwargs["model"] == "qwen"
    # Codex itself takes no temperature; the vLLM model gets the role's, spread for copy 1.
    assert local.await_args.kwargs["temperature"] == 0.5


@pytest.mark.asyncio
async def test_the_auto_selector_resolves_the_temperature_for_openrouter_free(openrouter_metadata):
    manager = APIClientManager()
    sent = mock.AsyncMock(return_value=dict(_OK))
    manager._openrouter_client = SimpleNamespace(
        generate_completion=sent,
        ensure_sampling_metadata=mock.AsyncMock(),
    )
    free_models = api_manager_module.free_model_manager
    with mock.patch.object(free_models, "looping_enabled", False), \
            mock.patch.object(free_models, "auto_selector_enabled", True):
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
    assert sent.await_args.kwargs["model"] == "openrouter/free"
    assert sent.await_args.kwargs["temperature"] == 0.9


@pytest.mark.asyncio
async def test_the_router_rejects_the_removed_temperature_argument():
    manager = APIClientManager()
    with pytest.raises(TypeError, match="temperature_variant"):
        await manager.generate_completion(
            task_id="agg_sub1_001",
            role_id="agg_sub1",
            model="m",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.0,
        )
