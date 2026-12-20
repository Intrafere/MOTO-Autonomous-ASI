"""Auto reasoning effort steps down when a reply spends its whole output allowance thinking."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, patch

import pytest

from backend.shared import reasoning_effort_ladder
from backend.shared.api_client_manager import APIClientManager
from backend.shared.models import ModelConfig
from backend.shared.openai_codex_client import OpenAICodexRequestError
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity
from backend.shared.reasoning_effort_ladder import next_lower_effort, sent_reasoning_effort
from backend.shared.subscription_providers.vllm import VLLM_PROFILE, VllmModelSettings

ROLE = "aggregator_submitter_1"
CLAUDE = "claude-haiku-5-5"
OUTPUT_CAP = 128_000
NOTE = APIClientManager.OUTPUT_CUT_OFF_RETRY_NOTE
# Note-only resends are unlimited by default; hand-back tests set this limit per call.
NOTE_RETRIES = 2

Events = List[Tuple[str, Dict[str, Any]]]


def _manager(effort: str = "auto", *, provider: str = "claude_api", model: str = CLAUDE) -> Tuple[APIClientManager, Events]:
    manager = APIClientManager()
    manager.configure_role(ROLE, ModelConfig(
        provider=provider, model_id=model,
        context_window=1_000_000, max_output_tokens=OUTPUT_CAP,
        openrouter_reasoning_effort=effort,
    ))
    events: Events = []

    async def record(event: str, data: Dict[str, Any]) -> None:
        events.append((event, data))

    manager.set_broadcast_callback(record)
    return manager, events


def _named(events: Events, name: str) -> List[Dict[str, Any]]:
    return [data for event, data in events if event == name]


def _reply(
    manager: APIClientManager,
    *,
    requested: Optional[str],
    answer: str,
    provider: str = "claude_api",
    model: str = CLAUDE,
    boosted: bool = False,
    finish_reason: Optional[str] = None,
    tool_calls: Optional[list] = None,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": answer}
    if tool_calls:
        message["tool_calls"] = tool_calls
    response = {
        "model": model,
        "choices": [{
            "finish_reason": finish_reason or ("stop" if answer else "length"),
            "message": message,
        }],
        "usage": {"prompt_tokens": 42_215, "completion_tokens": 20 if answer else OUTPUT_CAP},
    }
    return manager._annotate_response_with_call_metadata(
        response,
        task_id="task", role_id=ROLE, configured_model=model, actual_model=model,
        configured_provider=provider, actual_provider=provider, boosted=boosted,
        openrouter_reasoning_effort=requested,
    )


def _route(manager: APIClientManager, cut_off_at: set, calls: List[Dict[str, Any]], **reply_kwargs):
    """A routed call whose reply has no answer while the effort it sends is in ``cut_off_at``."""
    provider = reply_kwargs.get("provider", "claude_api")
    model = reply_kwargs.get("model", CLAUDE)

    async def routed(*, task_id: str, role_id: str, **kwargs) -> Dict[str, Any]:
        calls.append(kwargs)
        requested = manager._call_reasoning_effort(
            manager.get_role_config(role_id).openrouter_reasoning_effort,
            override=kwargs.get("_moto_reasoning_effort_override"),
            auto_step=(kwargs.get("_moto_auto_effort_steps") or {}).get("role"),
        )
        sent = await sent_reasoning_effort(provider, model, requested)
        return _reply(manager, requested=requested, answer="" if sent in cut_off_at else "{}", **reply_kwargs)

    return routed


async def _call(manager: APIClientManager, **kwargs) -> Dict[str, Any]:
    return await manager._generate_completion_once(
        task_id="proof_id_000", role_id=ROLE, model=CLAUDE,
        messages=[{"role": "user", "content": "hello"}], max_tokens=OUTPUT_CAP, **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model,expected", [
    ("openrouter", "vendor/model", ["xhigh", "high", "medium", "low"]),
    ("openai_codex_oauth", "gpt-5.5", ["xhigh", "high", "medium", "low"]),
    ("xai_grok_oauth", "grok-4", ["high", "medium", "low"]),
    ("claude_api", CLAUDE, ["max", "xhigh", "high", "medium", "low"]),
    ("claude_api", "claude-opus-4-6", ["max", "high", "medium", "low"]),
    ("amazon_bedrock", "anthropic.claude-haiku-5-5", ["max", "xhigh", "high", "medium", "low"]),
    ("kimi_code", "k3", ["max", "high", "low"]),
    ("sakana_fugu", "fugu", ["xhigh", "high"]),
])
async def test_every_provider_steps_down_through_its_own_levels(provider, model, expected):
    sent = [await sent_reasoning_effort(provider, model, "auto")]
    requested = "auto"
    while True:
        lower = await next_lower_effort(provider, model, requested)
        if lower is None:
            break
        current_sent, requested, lower_sent = lower
        assert current_sent == sent[-1]
        sent.append(lower_sent)
    assert sent == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model", [
    ("lm_studio", "local-model"),
    ("vllm", "local-model"),
    ("claude_api", "claude-haiku-4-5"),
    ("kimi_code", "kimi-for-coding-highspeed"),
    ("amazon_bedrock", "amazon.nova-pro-v1:0"),
    ("", "model"),
])
async def test_routes_without_an_effort_setting_never_step_down(provider, model):
    assert await sent_reasoning_effort(provider, model, "auto") is None
    assert await next_lower_effort(provider, model, "auto") is None


_VLLM_MODELS = {
    "gpt-oss": VllmModelSettings("gpt-oss", "reasoning_effort", ("low", "medium", "high")),
    "obj": VllmModelSettings("obj", "reasoning_object", ("low", "xhigh", "max")),
    "qwen3": VllmModelSettings("qwen3", "thinking_switch", (), "enable_thinking"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("model,expected", [
    ("gpt-oss", ["high", "medium", "low"]),
    ("obj", ["max", "xhigh", "low"]),
    ("qwen3", ["on"]),
    ("local-model", [None]),
])
async def test_vllm_steps_down_only_through_a_models_listed_levels(model, expected):
    with patch.object(VLLM_PROFILE, "client", SimpleNamespace(model_settings=_VLLM_MODELS.get)):
        sent = [await sent_reasoning_effort("vllm", model, "auto")]
        requested = "auto"
        while (lower := await next_lower_effort("vllm", model, requested)) is not None:
            _, requested, lower_sent = lower
            sent.append(lower_sent)
    assert sent == expected


@pytest.mark.asyncio
async def test_a_failed_effort_lookup_means_no_step_down():
    with patch.object(reasoning_effort_ladder, "get_api_key_subscription_client", side_effect=RuntimeError("boom")):
        assert await next_lower_effort("claude_api", CLAUDE, "auto") is None


def test_a_step_down_only_replaces_auto():
    effort = APIClientManager._call_reasoning_effort
    assert effort("auto", override=None, auto_step="high") == "high"
    assert effort("max", override=None, auto_step="high") == "max"
    assert effort("auto", override="low", auto_step="high") == "low"
    assert effort("auto", override=None, auto_step=None) == "auto"


@pytest.mark.asyncio
async def test_auto_reply_with_no_answer_steps_down_until_an_answer_arrives():
    manager, events = _manager()
    calls: List[Dict[str, Any]] = []
    with patch.object(manager, "_generate_completion_once_routed", new=_route(manager, {"max", "xhigh"}, calls)):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "{}"
    assert [call.get("_moto_auto_effort_steps") for call in calls] == [None, {"role": "xhigh"}, {"role": "high"}]
    # Every resend asks the model to reach its answer sooner; the first send does not.
    assert calls[0]["messages"] == [{"role": "user", "content": "hello"}]
    assert [call["messages"] for call in calls[1:]] == [[{"role": "user", "content": f"hello\n\n{NOTE}"}]] * 2

    steps = _named(events, "provider_retry_cooldown")
    assert [step["retry_attempt"] for step in steps] == [1, 2]
    first, second = steps
    assert first["reason"] == "reasoning_output_exhausted"
    assert first["retry_after_seconds"] == 0
    assert first["workflow_mode"] == "aggregator"
    assert first["role_id"] == ROLE
    assert first["model"] == CLAUDE
    assert first["provider"] == "claude_api"
    assert first["route_identity"] and first["message"].startswith(first["route_identity"])
    assert "reached its output limit (128,000 tokens) while still thinking at reasoning effort max" in first["message"]
    assert "wrote no answer" in first["message"]
    assert "stepping down from max to xhigh" in first["message"]
    assert "asking the model to reach its answer sooner" in first["message"]
    assert "stepping down from xhigh to high" in second["message"]
    assert first["event_id"] != second["event_id"]
    assert first["correlation_id"] == second["correlation_id"]
    assert not _named(events, "model_output_contract_failed")


@pytest.mark.asyncio
async def test_a_stepped_down_role_keeps_its_lower_effort_until_its_settings_change():
    manager, events = _manager()
    calls: List[Dict[str, Any]] = []
    with patch.object(manager, "_generate_completion_once_routed", new=_route(manager, {"max"}, calls)):
        await _call(manager)
        events.clear()
        calls.clear()
        await _call(manager)
        assert [call.get("_moto_auto_effort_steps") for call in calls] == [{"role": "xhigh"}]
        assert not events

        # Saving the same settings again keeps the lower effort.
        manager.configure_role(ROLE, manager.get_role_config(ROLE))
        calls.clear()
        await _call(manager)
        assert [call.get("_moto_auto_effort_steps") for call in calls] == [{"role": "xhigh"}]

        manager.configure_role(ROLE, manager.get_role_config(ROLE).model_copy(update={"max_output_tokens": 64_000}))
        calls.clear()
        await _call(manager)
        assert calls[0].get("_moto_auto_effort_steps") is None


@pytest.mark.asyncio
async def test_a_call_never_steps_back_above_what_a_parallel_call_already_reached():
    manager, events = _manager()
    calls: List[Dict[str, Any]] = []
    route = _route(manager, {"max", "xhigh"}, calls)

    async def routed(**kwargs) -> Dict[str, Any]:
        response = await route(**kwargs)
        if len(calls) == 1:
            # Another call on this role finished stepping down while this call ran at max.
            manager._remember_auto_effort_step(ROLE, "role", model=CLAUDE, effort="high")
        return response

    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "{}"
    assert [call.get("_moto_auto_effort_steps") for call in calls] == [None, {"role": "high"}]
    (step,) = _named(events, "provider_retry_cooldown")
    assert "stepping down from max to high" in step["message"]


@pytest.mark.asyncio
async def test_auto_with_no_lower_effort_left_resends_with_the_note_then_returns_the_reply():
    manager, events = _manager()
    calls: List[Dict[str, Any]] = []
    every_level = {"max", "xhigh", "high", "medium", "low"}
    with patch.object(manager, "_generate_completion_once_routed", new=_route(manager, every_level, calls)):
        response = await _call(manager, _moto_output_cut_off_note_retries=NOTE_RETRIES)

    assert response["choices"][0]["message"]["content"] == ""
    assert len(calls) == 5 + NOTE_RETRIES
    # The note-only resends stay at the lowest level.
    assert [call.get("_moto_auto_effort_steps") for call in calls[5:]] == [{"role": "low"}] * NOTE_RETRIES
    steps = _named(events, "provider_retry_cooldown")
    assert [step["retry_attempt"] for step in steps] == list(range(1, 5 + NOTE_RETRIES))
    assert len({step["correlation_id"] for step in steps}) == 1
    assert "Auto reasoning effort has no lower level left" in steps[4]["message"]
    assert "asking the model to reach its answer sooner (extra try 1 of 2)" in steps[4]["message"]
    assert "(extra try 2 of 2)" in steps[5]["message"]
    (failure,) = _named(events, "model_output_contract_failed")
    assert "while still thinking at reasoning effort low" in failure["message"]
    # Every resend carried the note: four step-downs and two note-only resends.
    assert "MOTO asked it 6 times to reach its answer sooner" in failure["message"]
    assert "no lower level to step down to" in failure["message"]
    assert failure["contract_stage"] == "output_limit"
    assert failure["activity_classification"] == "operational"
    assert failure["workflow_mode"] == "aggregator"
    assert failure["route_identity"] and failure["message"].startswith(failure["route_identity"])


@pytest.mark.asyncio
async def test_an_effort_the_user_chose_is_never_lowered():
    manager, events = _manager("max")
    calls: List[Dict[str, Any]] = []
    with patch.object(manager, "_generate_completion_once_routed", new=_route(manager, {"max"}, calls)):
        response = await _call(manager, _moto_output_cut_off_note_retries=NOTE_RETRIES)

    assert response["choices"][0]["message"]["content"] == ""
    assert len(calls) == 1 + NOTE_RETRIES
    assert all(call.get("_moto_auto_effort_steps") is None for call in calls)
    assert all(call["messages"][-1]["content"].endswith(NOTE) for call in calls[1:])
    steps = _named(events, "provider_retry_cooldown")
    assert len(steps) == NOTE_RETRIES
    assert all(step["reason"] == "reasoning_output_exhausted" for step in steps)
    assert "set to a fixed level, so MOTO did not lower it" in steps[0]["message"]
    assert "reach its answer sooner (extra try 1 of 2)" in steps[0]["message"]
    (failure,) = _named(events, "model_output_contract_failed")
    assert "at reasoning effort max and wrote no answer" in failure["message"]
    assert "set to a fixed level, so MOTO did not lower it" in failure["message"]


@pytest.mark.asyncio
async def test_a_caller_effort_override_is_never_stepped_down_or_remembered():
    manager, events = _manager()
    calls: List[Dict[str, Any]] = []
    with patch.object(manager, "_generate_completion_once_routed", new=_route(manager, {"max", "low"}, calls)):
        await _call(manager, _moto_reasoning_effort_override="low", _moto_output_cut_off_note_retries=NOTE_RETRIES)
        assert len(calls) == 1 + NOTE_RETRIES
        assert {call["_moto_reasoning_effort_override"] for call in calls} == {"low"}
        (failure,) = _named(events, "model_output_contract_failed")
        assert "fixed level" not in failure["message"]
        assert "Raise this role's Max Output Tokens" in failure["message"]

        # The role's own Auto calls still start from the highest effort.
        calls.clear()
        await _call(manager)
        assert calls[0].get("_moto_auto_effort_steps") is None


def _boost(*, next_count: int = 0) -> SimpleNamespace:
    """A Boost manager whose Boost route uses Auto effort; Boost Next uses its real decrement rule."""
    boost = SimpleNamespace(
        boost_config=SimpleNamespace(
            boost_reasoning_effort="auto", boost_model_id="vendor/boost", enabled=True,
        ),
        boost_always_prefer=False,
        boost_next_count=next_count,
        boosted_categories=set(),
        boosted_task_ids=set(),
        _extract_role_prefix=lambda task_id: task_id.rsplit("_", 1)[0],
    )

    async def consume_boost_count() -> None:
        if boost.boost_next_count > 0:
            boost.boost_next_count -= 1

    boost.consume_boost_count = consume_boost_count
    return boost


def _boost_route(manager: APIClientManager, calls: List[Dict[str, Any]], cut_off_at: set, *, boost_fails: bool = False):
    """A routed call on the Boost route while Boost applies, else on the role's own route.

    The Boost reply has no answer while the effort it sends is in ``cut_off_at``.
    """
    async def routed(*, task_id: str, role_id: str, **kwargs) -> Dict[str, Any]:
        calls.append(kwargs)
        steps = kwargs.get("_moto_auto_effort_steps") or {}
        forced = kwargs.get("_moto_force_boost_mode")
        mode = None if forced == "__none__" else forced
        if mode and not boost_fails:
            requested = manager._call_reasoning_effort("auto", override=None, auto_step=steps.get("boost"))
            sent = await sent_reasoning_effort("openrouter", "vendor/boost", requested)
            return _reply(
                manager, requested=requested, answer="" if sent in cut_off_at else "{}",
                provider="openrouter", model="vendor/boost", boosted=True,
            )
        return _reply(manager, requested="low", answer="{}")

    return routed


@pytest.mark.asyncio
async def test_boost_next_step_down_stays_on_boost_and_uses_one_count():
    manager, events = _manager("low")
    boost = _boost(next_count=1)
    calls: List[Dict[str, Any]] = []
    with patch("backend.shared.api_client_manager.boost_manager", boost), \
            patch.object(manager, "_generate_completion_once_routed",
                         new=_boost_route(manager, calls, {"xhigh", "high"})):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "{}"
    assert manager.extract_call_metadata(response)["boosted"] is True
    # Every resend keeps the first send's Boost decision, even after the last count is due.
    assert [call["_moto_force_boost_mode"] for call in calls] == ["next_count"] * 3
    assert all("_moto_consume_boost_count" not in call for call in calls)
    assert [call.get("_moto_auto_effort_steps") for call in calls] == [None, {"boost": "high"}, {"boost": "medium"}]
    assert len(_named(events, "provider_retry_cooldown")) == 2
    assert boost.boost_next_count == 0


@pytest.mark.asyncio
async def test_boost_next_reply_cut_off_at_every_level_uses_one_count():
    manager, events = _manager("low")
    boost = _boost(next_count=3)
    calls: List[Dict[str, Any]] = []
    every_level = {"xhigh", "high", "medium", "low"}
    with patch("backend.shared.api_client_manager.boost_manager", boost), \
            patch.object(manager, "_generate_completion_once_routed",
                         new=_boost_route(manager, calls, every_level)):
        response = await _call(manager, _moto_output_cut_off_note_retries=NOTE_RETRIES)

    # The cut-off reply goes back unchanged as the one boosted answer of this call.
    assert response["choices"][0]["message"]["content"] == ""
    assert len(calls) == 4 + NOTE_RETRIES
    assert [call["_moto_force_boost_mode"] for call in calls] == ["next_count"] * (4 + NOTE_RETRIES)
    assert len(_named(events, "model_output_contract_failed")) == 1
    assert boost.boost_next_count == 2


@pytest.mark.asyncio
async def test_boost_next_count_is_kept_when_the_reply_comes_from_the_primary_route():
    manager, _events = _manager("low")
    boost = _boost(next_count=2)
    calls: List[Dict[str, Any]] = []
    with patch("backend.shared.api_client_manager.boost_manager", boost), \
            patch.object(manager, "_generate_completion_once_routed",
                         new=_boost_route(manager, calls, set(), boost_fails=True)):
        response = await _call(manager)

    assert manager.extract_call_metadata(response)["boosted"] is False
    assert boost.boost_next_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("forced,consume", [("next_count", False), ("__none__", True)])
async def test_a_caller_pinned_boost_decision_and_count_ownership_are_kept(forced, consume):
    manager, _events = _manager("low")
    boost = _boost(next_count=2)
    calls: List[Dict[str, Any]] = []
    with patch("backend.shared.api_client_manager.boost_manager", boost), \
            patch.object(manager, "_generate_completion_once_routed",
                         new=_boost_route(manager, calls, {"xhigh"})):
        await _call(manager, _moto_force_boost_mode=forced, _moto_consume_boost_count=consume)

    assert {call["_moto_force_boost_mode"] for call in calls} == {forced}
    # Supercharge consumes once for its whole answer; a Boost-free call never consumes.
    assert boost.boost_next_count == 2


@pytest.mark.asyncio
async def test_boost_steps_down_its_own_auto_effort_without_touching_the_role():
    manager, events = _manager("low")
    boost = _boost()
    calls: List[Dict[str, Any]] = []

    async def routed(*, task_id: str, role_id: str, **kwargs) -> Dict[str, Any]:
        calls.append(kwargs)
        steps = kwargs.get("_moto_auto_effort_steps") or {}
        requested = manager._call_reasoning_effort("auto", override=None, auto_step=steps.get("boost"))
        assert manager._call_reasoning_effort("low", override=None, auto_step=steps.get("role")) == "low"
        return _reply(
            manager, requested=requested, answer="" if requested == "auto" else "{}",
            provider="openrouter", model="vendor/boost", boosted=True,
        )

    with patch("backend.shared.api_client_manager.boost_manager", boost), \
            patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)
        calls.clear()
        await _call(manager)
        remembered = calls[0].get("_moto_auto_effort_steps")

    assert response["choices"][0]["message"]["content"] == "{}"
    (step,) = _named(events, "provider_retry_cooldown")
    assert "stepping down from xhigh to high" in step["message"]
    assert step["route_kind"] == "boost"
    assert remembered == {"boost": "high"}


@pytest.mark.asyncio
async def test_codex_output_truncation_error_steps_down_under_auto():
    manager, events = _manager(provider="openai_codex_oauth", model="gpt-5.5")
    truncated = OpenAICodexRequestError(
        "OpenAI Codex stream ended with status=incomplete. Detail: {\"reason\": \"max_output_tokens\"}",
        error_code="max_output_tokens", failure_kind="output_truncated",
    )
    answer = {"model": "gpt-5.5", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
    completion = AsyncMock(side_effect=[truncated, answer])
    with patch("backend.shared.api_client_manager.openai_codex_client.generate_completion", new=completion):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "ok"
    assert [call.kwargs["reasoning_effort"] for call in completion.await_args_list] == ["auto", "high"]
    (step,) = _named(events, "provider_retry_cooldown")
    assert "gpt-5.5 reached its output limit at reasoning effort xhigh before it finished its reply" in step["message"]
    assert "stepping down from xhigh to high" in step["message"]


@pytest.mark.asyncio
async def test_codex_output_truncation_at_a_chosen_effort_still_raises():
    manager, events = _manager("high", provider="openai_codex_oauth", model="gpt-5.5")
    truncated = OpenAICodexRequestError(
        "OpenAI Codex stream ended with status=incomplete. Detail: {\"reason\": \"max_output_tokens\"}",
        error_code="max_output_tokens", failure_kind="output_truncated",
    )
    completion = AsyncMock(side_effect=[truncated] * (1 + NOTE_RETRIES))
    with patch("backend.shared.api_client_manager.openai_codex_client.generate_completion", new=completion):
        with pytest.raises(OpenAICodexRequestError):
            await _call(manager, _moto_output_cut_off_note_retries=NOTE_RETRIES)

    assert completion.await_count == 1 + NOTE_RETRIES
    assert [call.kwargs["reasoning_effort"] for call in completion.await_args_list] == ["high"] * (1 + NOTE_RETRIES)
    (failure,) = _named(events, "model_output_contract_failed")
    assert "set to a fixed level" in failure["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_kwargs", [
    {"answer": "partial answer", "finish_reason": "length"},
    {"answer": "", "finish_reason": "length", "tool_calls": [{"id": "call_1", "type": "function"}]},
    {"answer": "", "finish_reason": "stop"},
])
async def test_only_a_reply_cut_off_with_no_answer_steps_down(reply_kwargs):
    manager, events = _manager()
    routed = AsyncMock(return_value=_reply(manager, requested="auto", **reply_kwargs))
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        await _call(manager)

    assert routed.await_count == 1
    assert not events


@pytest.mark.asyncio
async def test_a_model_with_no_effort_to_lower_is_resent_with_the_note():
    manager, events = _manager(provider="lm_studio", model="local-model")
    routed = AsyncMock(return_value=_reply(
        manager, requested=None, answer="", provider="lm_studio", model="local-model",
    ))
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        await _call(manager, _moto_output_cut_off_note_retries=NOTE_RETRIES)

    assert routed.await_count == 1 + NOTE_RETRIES
    steps = _named(events, "provider_retry_cooldown")
    assert len(steps) == NOTE_RETRIES
    assert "local-model reached its output limit (128,000 tokens) before writing any answer. MOTO is sending" in steps[0]["message"]
    assert all("reasoning effort" not in step["message"] for step in steps)
    (failure,) = _named(events, "model_output_contract_failed")
    assert "local-model reached its output limit (128,000 tokens) before writing any answer" in failure["message"]
    assert "reasoning effort" not in failure["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("effort,provider,model", [
    ("max", "claude_api", CLAUDE),
    ("auto", "lm_studio", "local-model"),
    ("auto", "vllm", "local-model"),
    ("high", "openrouter", "vendor/model"),
])
async def test_a_noted_resend_that_answers_goes_back_on_every_route(effort, provider, model):
    manager, events = _manager(effort, provider=provider, model=model)
    replies = [
        _reply(manager, requested=effort, answer="", provider=provider, model=model),
        _reply(manager, requested=effort, answer="{}", provider=provider, model=model),
    ]
    routed = AsyncMock(side_effect=replies)
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "{}"
    assert routed.await_count == 2
    assert routed.await_args_list[1].kwargs["messages"][-1]["content"].endswith(NOTE)
    assert len(_named(events, "provider_retry_cooldown")) == 1
    assert not _named(events, "model_output_contract_failed")


def test_the_note_follows_the_last_turn_without_changing_or_stacking():
    plain = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    noted = APIClientManager._with_output_cut_off_note(plain)
    assert noted == [plain[0], {"role": "user", "content": f"task\n\n{NOTE}"}]
    assert plain[1]["content"] == "task"
    # Built from the caller's messages each time, so a second resend has one note.
    assert APIClientManager._with_output_cut_off_note(plain) == noted

    tool_turn = [{"role": "user", "content": "task"}, {"role": "tool", "tool_call_id": "c", "content": "42"}]
    assert APIClientManager._with_output_cut_off_note(tool_turn) == [*tool_turn, {"role": "user", "content": NOTE}]
    structured = [{"role": "user", "content": [{"type": "text", "text": "task"}]}]
    assert APIClientManager._with_output_cut_off_note(structured) == [*structured, {"role": "user", "content": NOTE}]


@pytest.mark.asyncio
async def test_a_noted_resend_too_large_for_the_context_returns_the_earlier_cut_off():
    manager, events = _manager("max")
    cut_off = _reply(manager, requested="max", answer="")
    too_large = ProviderContextLengthError(
        "prompt too long", route=ProviderRouteIdentity(provider="claude_api", model=CLAUDE, role_id=ROLE),
    )
    routed = AsyncMock(side_effect=[cut_off, too_large])
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)

    assert response is cut_off
    assert routed.await_count == 2
    (failure,) = _named(events, "model_output_contract_failed")
    assert "no longer fit the context window" in failure["message"]
    # The rejected request never reached the model, so no ask is claimed.
    assert "MOTO asked it" not in failure["message"]


@pytest.mark.asyncio
async def test_a_failed_resend_returns_the_earlier_cut_off_instead_of_its_error():
    manager, events = _manager("max")
    cut_off = _reply(manager, requested="max", answer="")
    routed = AsyncMock(side_effect=[cut_off, cut_off, RuntimeError("template rejects two user turns")])
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)

    assert response is cut_off
    assert routed.await_count == 3
    (failure,) = _named(events, "model_output_contract_failed")
    assert "MOTO asked it once to reach its answer sooner" in failure["message"]
    assert "The request MOTO sent again failed (RuntimeError)" in failure["message"]


@pytest.mark.asyncio
async def test_max_call_time_stopping_a_resend_returns_the_earlier_cut_off():
    import asyncio

    from backend.shared.api_client_manager import RetryableProviderError

    manager, events = _manager("max")
    cut_off = _reply(manager, requested="max", answer="")
    resend_started = asyncio.Event()

    async def routed(**kwargs):
        if routed.calls:
            resend_started.set()
            await asyncio.sleep(3600)
        routed.calls += 1
        return cut_off

    routed.calls = 0

    async def max_call_time(call, *, task_id, role_id, model):
        # The role's Max call time ends the call while its noted resend runs.
        task = asyncio.ensure_future(call)
        await resend_started.wait()
        task.cancel()
        raise RetryableProviderError(
            provider="claude_api", provider_label="Claude API", role_id=role_id, model=model,
            reason="max_call_time_exceeded", message="stopped", task_id=task_id,
        )

    with patch.object(manager, "_generate_completion_once_routed", new=routed), \
            patch.object(manager, "_with_role_max_call_time", new=max_call_time):
        response = await _call(manager)

    assert response is cut_off
    (failure,) = _named(events, "model_output_contract_failed")
    assert "Max call time stopped the request MOTO sent again" in failure["message"]


@pytest.mark.asyncio
async def test_a_caller_held_to_one_call_gets_no_note_resends():
    manager, events = _manager("max")
    routed = AsyncMock(return_value=_reply(manager, requested="max", answer=""))
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        await _call(manager, _moto_output_cut_off_note_retries=0)

    assert routed.await_count == 1
    assert "_moto_output_cut_off_note_retries" not in routed.await_args.kwargs
    assert not _named(events, "provider_retry_cooldown")
    assert len(_named(events, "model_output_contract_failed")) == 1


@pytest.mark.asyncio
async def test_token_measurement_uses_the_messages_that_produced_the_reply():
    manager, _events = _manager("max")
    replies = [_reply(manager, requested="max", answer=""), _reply(manager, requested="max", answer="{}")]
    with patch.object(manager, "_generate_completion_once_routed", new=AsyncMock(side_effect=replies)), \
            patch.object(manager, "_schedule_token_measurement") as measure:
        await _call(manager)

    measured = measure.call_args.args[1]
    assert measured[-1]["content"].endswith(NOTE)


@pytest.mark.asyncio
async def test_a_context_error_on_the_first_send_still_raises():
    manager, _events = _manager("max")
    too_large = ProviderContextLengthError(
        "prompt too long", route=ProviderRouteIdentity(provider="claude_api", model=CLAUDE, role_id=ROLE),
    )
    with patch.object(manager, "_generate_completion_once_routed", new=AsyncMock(side_effect=too_large)):
        with pytest.raises(ProviderContextLengthError):
            await _call(manager)


def test_note_only_resends_have_no_limit_by_default():
    assert APIClientManager.OUTPUT_CUT_OFF_NOTE_RETRIES is None


@pytest.mark.asyncio
@pytest.mark.parametrize("effort,provider,model", [
    ("max", "claude_api", CLAUDE),
    ("auto", "lm_studio", "local-model"),
])
async def test_a_route_that_cannot_lower_effort_keeps_resending_until_an_answer(effort, provider, model):
    manager, events = _manager(effort, provider=provider, model=model)
    cut_offs = [_reply(manager, requested=effort, answer="", provider=provider, model=model) for _ in range(12)]
    answer = _reply(manager, requested=effort, answer="{}", provider=provider, model=model)
    routed = AsyncMock(side_effect=[*cut_offs, answer])
    with patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await _call(manager)

    assert response["choices"][0]["message"]["content"] == "{}"
    assert routed.await_count == 13
    assert all(call.kwargs["messages"][-1]["content"].endswith(NOTE) for call in routed.await_args_list[1:])
    steps = _named(events, "provider_retry_cooldown")
    assert [step["retry_attempt"] for step in steps] == list(range(1, 13))
    assert "(extra try 12)" in steps[-1]["message"] and " of " not in steps[-1]["message"].split("extra try")[1]
    assert not _named(events, "model_output_contract_failed")
