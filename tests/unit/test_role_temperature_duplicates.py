"""Duplicate-copy detection for per-role temperature, and the copy number reaching real calls."""
from types import SimpleNamespace
from unittest import mock

import pytest

from backend.aggregator.agents import submitter as submitter_module
from backend.aggregator.agents.submitter import SubmitterAgent
from backend.aggregator.core import coordinator as coordinator_module
from backend.aggregator.core.coordinator import Coordinator
from backend.leanoj.core import leanoj_coordinator as leanoj_module
from backend.leanoj.core.leanoj_coordinator import LeanOJCoordinator
from backend.shared.config import rag_config, system_config
from backend.shared.models import LeanOJRoleConfig, LeanOJStartRequest, ModelConfig, SubmitterConfig
from backend.shared.role_temperature import duplicate_variants


def _submitter(submitter_id, model, provider="openrouter"):
    return SubmitterConfig(
        submitter_id=submitter_id,
        provider=provider,
        model_id=model,
        context_window=1000,
        max_output_tokens=100,
    )


def _variants(configs):
    return duplicate_variants(enumerate(configs, start=1))


# --- C6: LM Studio numeric :# instances -------------------------------------


def test_lm_studio_sibling_instances_count_as_copies_of_one_model(monkeypatch):
    monkeypatch.setattr(system_config, "generic_mode", False)
    configs = [_submitter(i, model, "lm_studio") for i, model in enumerate(("qwen3-32b", "qwen3-32b:2", "qwen3-32b:3"), 1)]
    assert _variants(configs) == {1: 0, 2: 1, 3: 2}


def test_only_lm_studio_drops_a_numeric_suffix(monkeypatch):
    monkeypatch.setattr(system_config, "generic_mode", False)
    assert _variants([_submitter(1, "vendor/m"), _submitter(2, "vendor/m:free")]) == {1: 0, 2: 0}
    assert _variants([_submitter(1, "m", "vllm"), _submitter(2, "m:2", "vllm")]) == {1: 0, 2: 0}
    assert _variants([_submitter(1, "a:2", "lm_studio"), _submitter(2, "b:2", "lm_studio")]) == {1: 0, 2: 0}


# --- C7: key follows the route actually called -------------------------------


def test_generic_mode_counts_every_provider_as_openrouter(monkeypatch):
    configs = [_submitter(1, "x/y", "lm_studio"), _submitter(2, "x/y", "openrouter")]
    monkeypatch.setattr(system_config, "generic_mode", False)
    assert _variants(configs) == {1: 0, 2: 0}
    monkeypatch.setattr(system_config, "generic_mode", True)
    assert _variants(configs) == {1: 0, 2: 1}


def test_openrouter_key_uses_the_model_actually_called(monkeypatch):
    monkeypatch.setattr(system_config, "generic_mode", False)
    configs = [
        ModelConfig(provider="openrouter", model_id="Display Name", openrouter_model_id="x/y"),
        ModelConfig(provider="openrouter", model_id="x/y"),
        ModelConfig(provider="openrouter", model_id="x/y", openrouter_model_id="x/z"),
    ]
    assert _variants(configs) == {1: 0, 2: 1, 3: 0}


# --- C5: a lane disabled in one manual run runs again in the next ------------


class _FakeSubmitterAgent:
    generated: list = []

    def __init__(self, submitter_id, coordinator=None, **_kwargs):
        self.submitter_id = submitter_id
        self.role_id = f"aggregator_submitter_{submitter_id}"
        self.coordinator = coordinator
        self.task_sequence = 0

    async def initialize(self):
        return None

    def set_submission_callback(self, _callback):
        return None

    def set_task_tracking_callback(self, _callback):
        return None

    async def _generate_submission(self):
        _FakeSubmitterAgent.generated.append(self.submitter_id)
        if self.submitter_id == len(self.coordinator.submitters):
            self.coordinator.is_running = False
        return None


class _FakeValidatorAgent:
    def __init__(self, **_kwargs):
        self.role_id = "aggregator_validator"
        self.task_sequence = 0
        self.coordinator = None

    async def initialize(self):
        return None

    def set_task_tracking_callback(self, _callback):
        return None


async def _initialize(coordinator, configs):
    await coordinator.initialize(
        user_prompt="Solve it.",
        submitter_configs=configs,
        validator_model=configs[0].model_id,
        validator_provider=configs[0].provider,
        user_files=[],
        skip_stats_load=True,
    )


@pytest.fixture
def fake_aggregator_runtime(monkeypatch):
    monkeypatch.setattr(coordinator_module, "SubmitterAgent", _FakeSubmitterAgent)
    monkeypatch.setattr(coordinator_module, "ValidatorAgent", _FakeValidatorAgent)
    monkeypatch.setattr(coordinator_module.lm_studio_client, "get_loaded_models", mock.AsyncMock(return_value=[]))
    monkeypatch.setattr(coordinator_module.shared_training_memory, "initialize", mock.AsyncMock())
    monkeypatch.setattr(coordinator_module.shared_training_memory, "set_rechunk_callback", lambda _cb: None)
    monkeypatch.setattr(coordinator_module.api_client_manager, "configure_role", lambda **_kwargs: None)
    from backend.aggregator.core.context_allocator import context_allocator

    monkeypatch.setattr(context_allocator, "set_context_windows", lambda *_args: None)
    monkeypatch.setattr(rag_config, "submitter_context_window", rag_config.submitter_context_window)
    monkeypatch.setattr(rag_config, "submitter_max_output_tokens", rag_config.submitter_max_output_tokens)
    _FakeSubmitterAgent.generated = []


@pytest.mark.asyncio
async def test_reinitialize_restores_the_duplicate_spread_of_a_disabled_lane(fake_aggregator_runtime):
    coordinator = Coordinator()
    configs = [_submitter(i, "a/model") for i in (1, 2, 3)]
    await _initialize(coordinator, configs)
    coordinator.disabled_submitter_ids.add(1)
    assert [coordinator.submitter_temperature_variant(i) for i in (2, 3)] == [0, 1]

    await _initialize(coordinator, configs)

    assert coordinator.disabled_submitter_ids == set()
    assert [coordinator.submitter_temperature_variant(i) for i in (1, 2, 3)] == [0, 1, 2]


@pytest.mark.asyncio
async def test_reinitialize_runs_a_previously_disabled_single_model_lane(fake_aggregator_runtime, monkeypatch):
    coordinator = Coordinator()
    configs = [_submitter(i, "a/model", "lm_studio") for i in (1, 2)]
    await _initialize(coordinator, configs)
    assert coordinator.single_model_mode is True
    coordinator.disabled_submitter_ids.add(1)

    await _initialize(coordinator, configs)
    monkeypatch.setattr(coordinator, "_check_and_update_pause_state", mock.AsyncMock())
    monkeypatch.setattr(coordinator, "should_pause_submitter", mock.AsyncMock(return_value=False))
    coordinator.is_running = True
    await coordinator._single_model_workflow()

    assert _FakeSubmitterAgent.generated == [1, 2]


# --- C8: the copy number reaches the real completion calls -------------------


def _completion(content):
    return {"choices": [{"message": {"content": content}}]}


@pytest.mark.asyncio
async def test_submitter_main_call_and_json_repair_retry_send_the_copy_number(monkeypatch):
    coordinator = SimpleNamespace(
        submitter_temperature_variant=lambda submitter_id: 2 if submitter_id == 3 else 0,
        get_projected_shared_training_content=mock.AsyncMock(return_value=""),
        get_completion_review_guidance=mock.AsyncMock(return_value=()),
        validator_model="a/model",
    )
    agent = SubmitterAgent(
        submitter_id=3,
        model_name="a/model",
        user_prompt="Solve it.",
        user_files_content={},
        context_window=32000,
        max_output_tokens=2000,
        coordinator=coordinator,
    )
    agent.local_memory = SimpleNamespace(
        get_rejection_entries=mock.AsyncMock(return_value=[]),
        render_rejections=lambda _entries: "",
        add_rejection=mock.AsyncMock(),
    )
    monkeypatch.setattr(system_config, "lean4_enabled", False)
    monkeypatch.setattr(
        submitter_module.context_allocator,
        "allocate_submitter_context",
        mock.AsyncMock(return_value={"direct": "", "rag_context": None}),
    )
    monkeypatch.setattr(submitter_module.api_client_manager, "prewarm_assistant_memory_context", mock.AsyncMock())
    monkeypatch.setattr(submitter_module.api_client_manager, "extract_call_metadata", lambda _response: {})
    monkeypatch.setattr(submitter_module.lm_studio_client, "cache_model_load_config", mock.AsyncMock())
    generate = mock.AsyncMock(side_effect=[
        _completion("not json at all"),
        _completion('{"submission": "An idea.", "reasoning": "Because."}'),
    ])
    monkeypatch.setattr(submitter_module.api_client_manager, "generate_completion", generate)

    submission = await agent._generate_submission()

    assert submission is not None and submission.content == "An idea."
    assert generate.await_count == 2
    assert generate.await_args_list[1].kwargs["task_id"].endswith("_retry1")
    assert [call.kwargs["temperature_variant"] for call in generate.await_args_list] == [2, 2]


def _leanoj_role():
    return LeanOJRoleConfig(model_id="same-model", context_window=8192, max_output_tokens=1024)


def _leanoj_request():
    return LeanOJStartRequest(
        user_prompt="Prove one equals one.",
        lean_template="import Mathlib\n\nexample : 1 = 1 := by\n  sorry",
        topic_generator=_leanoj_role(),
        topic_validator=_leanoj_role(),
        brainstorm_submitters=[_leanoj_role(), _leanoj_role()],
        brainstorm_validator=_leanoj_role(),
        path_decider=_leanoj_role(),
        final_solver=_leanoj_role(),
    )


async def _leanoj_coordinator(monkeypatch, variants):
    monkeypatch.setattr(system_config, "agent_conversation_memory_enabled", False)
    request = _leanoj_request()
    coordinator = LeanOJCoordinator()
    await coordinator.initialize(request)

    async def noop(*_args, **_kwargs):
        return None

    async def fake_call_json(_config, _task_prefix, _role_id, _prompt, **kwargs):
        variants.append(kwargs.get("temperature_variant"))
        coordinator._stop_event.set()
        return {"topic": "", "submission": "Use rfl.", "reasoning": "direct"}

    async def fake_context(*_args, **_kwargs):
        return {}

    coordinator._persist_state = noop
    coordinator._broadcast = noop
    coordinator._build_context_blocks = fake_context
    coordinator._call_json = fake_call_json
    return coordinator, request


@pytest.mark.asyncio
async def test_leanoj_topic_submitters_send_the_copy_number(monkeypatch):
    variants = []
    coordinator, request = await _leanoj_coordinator(monkeypatch, variants)
    for index, submitter in enumerate(request.brainstorm_submitters, start=1):
        coordinator._stop_event.clear()
        queue = leanoj_module.asyncio.Queue()
        await coordinator._topic_submitter_loop(request, index, submitter, queue, target_topics=3)
    assert variants == [0, 1]


@pytest.mark.asyncio
async def test_leanoj_brainstorm_submitters_send_the_copy_number(monkeypatch):
    variants = []
    coordinator, request = await _leanoj_coordinator(monkeypatch, variants)
    for index, submitter in enumerate(request.brainstorm_submitters, start=1):
        coordinator._stop_event.clear()
        queue = leanoj_module._LeanOJBrainstormSubmissionQueue(submitter_count=2)
        await coordinator._brainstorm_submitter_loop(request, index, submitter, queue)
    assert variants == [0, 1]


@pytest.mark.asyncio
async def test_leanoj_call_json_forwards_the_copy_number_to_the_router(monkeypatch):
    monkeypatch.setattr(system_config, "agent_conversation_memory_enabled", False)
    request = _leanoj_request()
    coordinator = LeanOJCoordinator()
    await coordinator.initialize(request)
    monkeypatch.setattr(leanoj_module.api_client_manager, "prewarm_assistant_memory_context", mock.AsyncMock())
    generate = mock.AsyncMock(return_value=_completion('{"submission": "Use rfl.", "reasoning": "direct"}'))
    monkeypatch.setattr(leanoj_module.api_client_manager, "generate_completion", generate)

    parsed = await coordinator._call_json(
        request.brainstorm_submitters[1],
        "leanoj_brainstorm_sub2",
        "leanoj_brainstorm_submitter_2",
        "Prove one equals one.",
        temperature_variant=1,
    )

    assert parsed["submission"] == "Use rfl."
    assert generate.await_args.kwargs["temperature_variant"] == 1


@pytest.mark.asyncio
async def test_calls_beyond_the_loaded_copies_spread_over_every_copy(monkeypatch):
    from backend.shared.lm_studio_client import LMStudioClient

    client = LMStudioClient()
    monkeypatch.setattr(
        client, "get_loaded_instance_groups", mock.AsyncMock(return_value={"qwen": ["qwen", "qwen:2"]})
    )
    monkeypatch.setattr(client, "_inflight_by_model", {})
    chosen = [(await client._select_completion_model("qwen"))[0] for _ in range(6)]
    assert sorted(chosen) == ["qwen"] * 3 + ["qwen:2"] * 3
    assert chosen[:2] == ["qwen", "qwen:2"]
