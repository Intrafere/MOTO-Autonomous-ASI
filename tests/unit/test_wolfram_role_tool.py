"""Wolfram Alpha for brainstorm, proof and Proof Solver roles, through the shared router."""
import inspect
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.shared import openrouter_client as openrouter_module
from backend.shared import wolfram_alpha_client as wolfram_module
from backend.shared.api_client_manager import APIClientManager, RetryableProviderError
from backend.shared.boost_manager import boost_manager
from backend.shared.config import system_config
from backend.shared.models import BoostConfig, LeanOJRoleConfig, ModelConfig
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity
from backend.shared.subscription_providers.registry import get_api_key_subscription_client, vllm_client
from backend.shared.wolfram_tool import (
    WOLFRAM_MAX_CALLS_PER_SUBMISSION,
    WOLFRAM_TOOL_NAME,
    WOLFRAM_USE_LEAN,
    WOLFRAM_USE_RESEARCH,
    explain_divisor_list,
    wolfram_role_guidance,
    wolfram_use_for_brainstorm,
)

ROLE = "aggregator_submitter_1"
PROMPT = "Solve the task. Respond with JSON."


class FakeWolfram:
    def __init__(self):
        self.queries = []

    async def query(self, text):
        self.queries.append(text)
        return f"result for {text}"


@pytest.fixture
def wolfram(monkeypatch):
    client = FakeWolfram()
    monkeypatch.setattr(system_config, "wolfram_alpha_enabled", True)
    monkeypatch.setattr(wolfram_module, "_wolfram_alpha_client", client)
    monkeypatch.setattr(openrouter_module, "_TOOL_SUPPORT_METADATA", {})
    monkeypatch.setattr(openrouter_module, "_TOOLS_REFUSED_AT", {})
    return client


def _reply(content="", *queries, usage=(10, 5)):
    message = {"role": "assistant", "content": content}
    if queries:
        message["tool_calls"] = [
            {
                "id": f"call-{index}",
                "type": "function",
                "function": {
                    "name": WOLFRAM_TOOL_NAME,
                    "arguments": json.dumps({"query": query, "purpose": "check"}),
                },
            }
            for index, query in enumerate(queries)
        ]
    return {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
    }


def _manager(replies, *, context_window=64000, supercharge=False):
    manager = APIClientManager()
    manager.configure_role(ROLE, ModelConfig(
        provider="openrouter", model_id="role/model", context_window=context_window,
        max_output_tokens=512, supercharge_enabled=supercharge, supercharge_acceptance_depth=1,
    ))
    manager.configure_role("aggregator_validator", ModelConfig(
        provider="openrouter", model_id="validator/model", context_window=64000, max_output_tokens=512,
    ))
    calls, events = [], []
    replies = iter(replies)

    async def once(*, task_id, role_id, messages, **kwargs):
        calls.append({"role_id": role_id, "messages": messages, **kwargs})
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def broadcast(event, data):
        events.append((event, data))

    manager._generate_completion_once = once
    manager.set_broadcast_callback(broadcast)
    return manager, calls, events


async def _ask(manager, use=WOLFRAM_USE_LEAN, **kwargs):
    if use is not None:
        kwargs["_moto_wolfram_use"] = use
    return await manager.generate_completion(
        task_id="agg_sub1_001", role_id=ROLE, model="role/model",
        messages=[{"role": "user", "content": PROMPT}], max_tokens=512, **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("off", ["toggle", "client"])
async def test_disabled_wolfram_is_never_mentioned(wolfram, monkeypatch, off):
    if off == "toggle":
        monkeypatch.setattr(system_config, "wolfram_alpha_enabled", False)
    else:
        monkeypatch.setattr(wolfram_module, "_wolfram_alpha_client", None)
    manager, calls, events = _manager([_reply("answer")])

    await _ask(manager)

    assert len(calls) == 1
    assert calls[0]["messages"] == [{"role": "user", "content": PROMPT}]
    assert not calls[0].get("tools")
    assert "wolfram" not in json.dumps(calls, default=str).lower()
    assert events == []


@pytest.mark.asyncio
async def test_a_role_that_did_not_opt_in_is_unchanged(wolfram):
    manager, calls, _ = _manager([_reply("answer")])
    await _ask(manager, use=None)
    assert calls[0]["messages"] == [{"role": "user", "content": PROMPT}]
    assert not calls[0].get("tools")


@pytest.mark.asyncio
async def test_queries_run_and_only_the_final_answer_returns(wolfram):
    manager, calls, events = _manager([_reply("", "2+2", "3+3"), _reply("final", usage=(30, 7))])

    response = await _ask(manager)

    assert wolfram.queries == ["2+2", "3+3"]
    assert manager._response_text(response) == "final"
    assert calls[0]["tools"][0]["function"]["name"] == WOLFRAM_TOOL_NAME
    # The role's own prompt, with its response format, stays last.
    assert calls[0]["messages"][0]["content"].endswith(PROMPT)
    assert [m["role"] for m in calls[1]["messages"]] == ["user", "assistant", "tool", "tool"]
    assert manager.extract_call_usage(response) == {
        "model_calls": 2, "input_tokens": 40, "output_tokens": 12,
    }
    [(event, data)] = events
    assert event == "wolfram_tool_used"
    assert data["query_count"] == 2 and data["role_id"] == ROLE
    assert "2+2" not in json.dumps(data) and "result for" not in json.dumps(data)


@pytest.mark.asyncio
async def test_supercharge_still_runs_and_never_sees_tool_turns(wolfram):
    accept = _reply(json.dumps({"decision": "accept", "reasoning": "Good."}))
    manager, calls, _ = _manager([_reply("", "2+2"), _reply("The sum is 4."), accept], supercharge=True)

    response = await _ask(manager)

    assert [c["role_id"] for c in calls] == [ROLE, ROLE, "aggregator_validator"]
    assert not calls[2].get("tools")
    assert "wolfram" not in calls[2]["messages"][0]["content"].lower()
    assert manager.extract_call_metadata(response)["supercharged"] is True
    assert manager.extract_call_usage(response)["model_calls"] == 2


@pytest.mark.asyncio
async def test_an_unanswered_query_is_not_evidence_against_the_claim(wolfram, monkeypatch):
    monkeypatch.setattr(wolfram, "query", AsyncMock(return_value=None))
    manager, calls, _ = _manager([_reply("", "a; b"), _reply("answer")])
    await _ask(manager)
    reply = calls[1]["messages"][-1]["content"]
    assert "says nothing about whether the claim is true" in reply
    # Wolfram's short answers list every divisor, which a model once misread as "prime".
    query_help = calls[0]["tools"][0]["function"]["parameters"]["properties"]["query"]["description"]
    assert "ALL its divisors" in query_help and "prime factorization of 360" not in query_help


@pytest.mark.parametrize("reply, meaning", [
    ("1, 6101, 18401, 10996957, 112264501, 67092434657, 202355005757, and 1234567890123457",
     "prime factorization is 6101 * 18401 * 10996957"),
    ("1, 2, 3, 4, 6, and 12", "prime factorization is 2 * 2 * 3"),
    ("1 and 6101", "so it is prime"),
])
def test_a_divisor_list_is_labelled_with_the_factorization(reply, meaning):
    explained = explain_divisor_list(reply)
    assert explained.startswith(reply) and meaning in explained


@pytest.mark.parametrize("reply", ["1/3", "yes", "2 and 3", "1, 5, and 12", "1126253683833", "1, 3, 2, and 6"])
def test_other_replies_are_unchanged(reply):
    assert explain_divisor_list(reply) == reply


@pytest.mark.asyncio
async def test_budget_withdraws_the_tool(wolfram):
    manager, calls, _ = _manager([_reply("", *["1+1"] * (WOLFRAM_MAX_CALLS_PER_SUBMISSION + 1)), _reply("final")])
    assert manager._response_text(await _ask(manager)) == "final"
    assert len(wolfram.queries) == WOLFRAM_MAX_CALLS_PER_SUBMISSION
    assert calls[1]["tools"] is None


@pytest.mark.asyncio
async def test_the_tool_gives_way_when_it_does_not_fit(wolfram):
    manager, calls, _ = _manager([_reply("answer")], context_window=1100)
    assert manager._response_text(await _ask(manager)) == "answer"
    assert calls[0]["messages"] == [{"role": "user", "content": PROMPT}]


@pytest.mark.asyncio
async def test_failed_tool_conversation_is_answered_without_it(wolfram):
    manager, calls, _ = _manager([ValueError("tools rejected"), _reply("plain")])
    assert manager._response_text(await _ask(manager)) == "plain"
    assert calls[1]["messages"] == [{"role": "user", "content": PROMPT}]


@pytest.mark.asyncio
async def test_provider_failure_keeps_its_recovery_path(wolfram):
    error = RetryableProviderError(
        provider="openrouter", provider_label="OpenRouter", role_id=ROLE, model="role/model",
        reason="timeout", message="timed out",
    )
    manager, calls, _ = _manager([error])
    with pytest.raises(RetryableProviderError):
        await _ask(manager)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_model_without_tool_calling_is_not_told_about_it(wolfram):
    openrouter_module._record_sampling_metadata(
        [{"id": "role/model", "supported_parameters": ["temperature"]}]
    )
    try:
        manager, calls, _ = _manager([_reply("answer")])
        await _ask(manager)
        assert calls[0]["messages"] == [{"role": "user", "content": PROMPT}]
    finally:
        openrouter_module._SAMPLING_METADATA.pop("role/model", None)


@pytest.mark.asyncio
async def test_context_rejection_of_a_tool_turn_returns_to_the_plain_prompt(wolfram):
    rejection = ProviderContextLengthError(
        "too long", route=ProviderRouteIdentity(provider="openrouter", model="role/model", role_id=ROLE)
    )
    manager, calls, events = _manager([_reply("", "2+2"), rejection, _reply("plain")])

    response = await _ask(manager, _moto_context_shed_pending=False)

    assert manager._response_text(response) == "plain"
    # Tool turns ask for the rejection back; the plain call keeps the caller's own value.
    assert [c["_moto_context_shed_pending"] for c in calls] == [True, True, False]
    assert calls[2]["messages"] == [{"role": "user", "content": PROMPT}]
    # The query that did run is still reported.
    assert [data["query_count"] for _, data in events] == [1]


@pytest.mark.asyncio
async def test_one_answer_keeps_its_boost_and_counts_it_once(wolfram, monkeypatch):
    consumed = []

    async def consume():
        consumed.append(1)

    monkeypatch.setattr(boost_manager, "boost_config", BoostConfig(enabled=True, boost_model_id="boost/model"))
    monkeypatch.setattr(boost_manager, "boost_always_prefer", False)
    monkeypatch.setattr(boost_manager, "boost_next_count", 1)
    monkeypatch.setattr(boost_manager, "consume_boost_count", consume)
    boosted = {"boosted": True, "effective_model": "boost/model", "effective_provider": "openrouter"}
    replies = [_reply("", "2+2"), _reply("", "3+3"), _reply("done")]
    for reply in replies:
        reply[APIClientManager.CALL_METADATA_KEY] = dict(boosted)
    manager, calls, events = _manager(replies)

    await _ask(manager)

    assert {c["_moto_force_boost_mode"] for c in calls} == {"next_count"}
    assert not any(c["_moto_consume_boost_count"] for c in calls)
    assert consumed == [1]
    assert events[0][1]["model"] == "boost/model"


@pytest.mark.asyncio
async def test_a_role_on_its_local_fallback_is_judged_by_that_route(wolfram, monkeypatch):
    manager, calls, _ = _manager([_reply("answer")])
    manager._role_model_configs[ROLE].lm_studio_fallback_id = "vllm::local/model"
    manager._role_fallback_state[ROLE] = "lm_studio"
    monkeypatch.setattr(vllm_client, "_tools_refused", lambda model: model == "local/model")
    await _ask(manager)
    assert calls[0]["messages"] == [{"role": "user", "content": PROMPT}]


def test_openai_compatible_endpoint_reports_its_tool_setting(monkeypatch):
    client = get_api_key_subscription_client("openai_compatible")
    monkeypatch.setattr(client, "model_settings", lambda routed: SimpleNamespace(supports_tools=routed == "a::yes"))
    assert client.offers_tools("a::yes") is True
    assert client.offers_tools("a::no") is False


@pytest.mark.asyncio
async def test_leanoj_and_rigor_helpers_forward_the_choice(monkeypatch):
    from backend.compiler.agents.high_param_submitter import HighParamSubmitter
    from backend.leanoj.core.leanoj_coordinator import LeanOJCoordinator
    from backend.shared.api_client_manager import api_client_manager

    seen = []

    async def fake(**kwargs):
        seen.append(kwargs["_moto_wolfram_use"])
        return _reply('{"ok": true}')

    monkeypatch.setattr(api_client_manager, "generate_completion", fake)
    monkeypatch.setattr(api_client_manager, "prewarm_assistant_memory_context", AsyncMock())
    config = LeanOJRoleConfig(
        provider="openrouter", model_id="role/model", context_window=64000, max_output_tokens=512
    )
    await LeanOJCoordinator()._call_json(config, "leanoj_final", "leanoj_final_solver", "p", wolfram_use=WOLFRAM_USE_LEAN)
    monkeypatch.setattr(system_config, "compiler_high_param_context_window", 64000)
    monkeypatch.setattr(system_config, "compiler_high_param_max_output_tokens", 512)
    submitter = HighParamSubmitter("role/model", "prompt")
    await submitter._call_llm_and_parse(prompt="p", task_label="t", wolfram_use=WOLFRAM_USE_LEAN)
    assert seen == [WOLFRAM_USE_LEAN, WOLFRAM_USE_LEAN]


def test_only_lean_roles_get_the_translation_guidance(monkeypatch):
    assert "DIFFERENT LANGUAGES" in wolfram_role_guidance(WOLFRAM_USE_LEAN)
    assert "Lean" not in wolfram_role_guidance(WOLFRAM_USE_RESEARCH)
    monkeypatch.setattr(system_config, "lean4_enabled", False)
    assert wolfram_use_for_brainstorm() == WOLFRAM_USE_RESEARCH
    monkeypatch.setattr(system_config, "lean4_enabled", True)
    assert wolfram_use_for_brainstorm() == WOLFRAM_USE_LEAN


def test_every_relevant_role_opts_in():
    from backend.aggregator.agents.submitter import SubmitterAgent
    from backend.autonomous.agents.director_agent import DirectorAgent
    from backend.autonomous.agents.master_proof_agent import MasterProofAgent
    from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
    from backend.autonomous.agents.proof_identification_agent import ProofIdentificationAgent
    from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
    from backend.compiler.agents import high_param_submitter
    from backend.leanoj.core import leanoj_coordinator
    from backend.shared import brainstorm_proof_gate

    for owner, count in (
        (SubmitterAgent, 1), (ProofIdentificationAgent, 1), (MasterProofAgent, 1),
        (ProofFormalizationAgent, 2), (brainstorm_proof_gate, 1),
    ):
        assert inspect.getsource(owner).count("_moto_wolfram_use=") == count, owner
    assert inspect.getsource(high_param_submitter).count("wolfram_use=WOLFRAM_USE_LEAN") == 1
    # Brainstorm submitters and the final solver.
    assert inspect.getsource(leanoj_coordinator).count("wolfram_use=WOLFRAM_USE_LEAN") == 2
    # The direct answer and the Director's candidate solution.
    assert inspect.getsource(AutonomousCoordinator).count("_moto_wolfram_use=") == 1
    assert inspect.getsource(DirectorAgent.write_candidate_solution).count("_moto_wolfram_use=") == 1
    # Topic and title exploration children are left alone.
    assert inspect.getsource(AutonomousCoordinator).count("enable_wolfram_tool=False") == 2
