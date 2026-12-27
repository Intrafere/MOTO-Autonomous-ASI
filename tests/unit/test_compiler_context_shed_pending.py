"""Compiler call sites tell the router whether a context rejection can still shed.

``_moto_context_shed_pending`` is True while a provider context rejection would
lead to a smaller retry (oldest feedback entry or optional block dropped), and
False on the caller's last projection so the router may use the role's local
fallback for that one call.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.compiler.agents import high_param_submitter as hp_module
from backend.compiler.agents import writer_submitter as writer_module
from backend.compiler.agents.high_param_submitter import HighParamSubmitter
from backend.compiler.agents.writer_submitter import WritingSubmitter
from backend.shared.config import system_config
from backend.shared.models import ContextPack
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRepairRequiredError,
    ProviderRouteIdentity,
)


def _context_error() -> ProviderContextLengthError:
    return ProviderContextLengthError(
        "too large",
        route=ProviderRouteIdentity(provider="test", model="test-model"),
    )


def _completion(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def _shed_flags(generate: AsyncMock) -> list:
    return [call.kwargs["_moto_context_shed_pending"] for call in generate.await_args_list]


# ------------------------------------------------------------ Rigor & Proofs


@pytest.fixture
def rigor_submitter(monkeypatch):
    monkeypatch.setattr(system_config, "compiler_high_param_context_window", 10000)
    monkeypatch.setattr(system_config, "compiler_high_param_max_output_tokens", 1000)
    monkeypatch.setattr(
        hp_module.lm_studio_client, "cache_model_load_config", AsyncMock(return_value=None)
    )
    submitter = HighParamSubmitter(
        model_name="rigor-model",
        user_prompt="prove it",
        validator_context_window=10000,
        validator_max_tokens=1000,
    )
    return submitter


@pytest.mark.asyncio
async def test_critique_marks_shed_pending_until_last_rejection(rigor_submitter, monkeypatch):
    rigor_submitter.critique_rejection_memory = SimpleNamespace(
        get_rejection_entries=AsyncMock(return_value=["older", "newer"]),
        render_rejections=lambda selected: " | ".join(selected),
    )
    monkeypatch.setattr(
        hp_module,
        "build_critique_prompt",
        lambda **kwargs: f"CRITIQUE PROMPT {kwargs['rejection_feedback']}",
    )
    monkeypatch.setattr(hp_module, "report_model_output_normalizations", AsyncMock())
    reply = _completion(json.dumps({"critique_needed": False, "reasoning": "Sound."}))
    generate = AsyncMock(side_effect=[_context_error(), reply])
    monkeypatch.setattr(hp_module.api_client_manager, "generate_completion", generate)

    submission = await rigor_submitter.submit_critique(
        user_prompt="prove it",
        current_body="body",
        current_outline="outline",
        aggregator_db="",
    )

    assert submission.is_decline is True
    assert _shed_flags(generate) == [True, False]
    assert "older" not in generate.await_args_list[1].kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_rigor_call_sheds_on_real_call_context_rejection(rigor_submitter, monkeypatch):
    reply = _completion(json.dumps({"ok": True}))
    generate = AsyncMock(side_effect=[_context_error(), reply])
    monkeypatch.setattr(hp_module.api_client_manager, "generate_completion", generate)
    rebuild = AsyncMock(return_value="REBUILT PROMPT")

    parsed = await rigor_submitter._call_llm_and_parse(
        prompt="ORIGINAL PROMPT",
        task_label="rigor_discovery",
        provider_overflow_rebuild=rebuild,
    )

    assert parsed.data == {"ok": True}
    rebuild.assert_awaited_once()
    assert _shed_flags(generate) == [True, False]
    assert generate.await_args_list[1].kwargs["messages"][0]["content"] == "REBUILT PROMPT"


@pytest.mark.asyncio
async def test_rigor_call_rebuilt_retry_context_rejection_propagates(rigor_submitter, monkeypatch):
    generate = AsyncMock(side_effect=[_context_error(), _context_error()])
    monkeypatch.setattr(hp_module.api_client_manager, "generate_completion", generate)

    with pytest.raises(ProviderContextLengthError):
        await rigor_submitter._call_llm_and_parse(
            prompt="ORIGINAL PROMPT",
            task_label="rigor_discovery",
            provider_overflow_rebuild=AsyncMock(return_value="REBUILT PROMPT"),
        )

    assert _shed_flags(generate) == [True, False]


@pytest.mark.asyncio
async def test_rigor_call_without_rebuild_is_last_projection(rigor_submitter, monkeypatch):
    generate = AsyncMock(side_effect=[_context_error()])
    monkeypatch.setattr(hp_module.api_client_manager, "generate_completion", generate)

    with pytest.raises(ProviderContextLengthError):
        await rigor_submitter._call_llm_and_parse(
            prompt="ORIGINAL PROMPT", task_label="rigor_discovery"
        )

    assert _shed_flags(generate) == [False]


# ------------------------------------------------------------ Writing Submitter


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.setattr(system_config, "compiler_writer_context_window", 32768)
    monkeypatch.setattr(system_config, "compiler_writer_max_output_tokens", 4096)
    return WritingSubmitter("test-model", "Solve it.")


@pytest.mark.asyncio
async def test_feedback_retry_helper_marks_shed_pending(writer, monkeypatch):
    generate = AsyncMock(side_effect=[_context_error(), _completion("{}")])
    monkeypatch.setattr(writer_module.api_client_manager, "generate_completion", generate)

    _response, prompt = await writer._generate_with_feedback_retry(
        task_id="comp_writer_001",
        prompt="FULL",
        retained_entries=({"a": "1"}, {"b": "2"}),
        rebuild_prompt=AsyncMock(return_value="SHED"),
    )

    assert prompt == "SHED"
    assert _shed_flags(generate) == [True, False]


@pytest.mark.asyncio
async def test_outline_create_marks_shed_pending(writer, monkeypatch):
    monkeypatch.setattr(
        writer_module.compiler_rag_manager,
        "retrieve_for_mode",
        AsyncMock(return_value=ContextPack(text="")),
    )
    monkeypatch.setattr(
        writer_module.outline_memory,
        "get_creation_feedback_entries",
        AsyncMock(return_value=("", ["c1", "c2"])),
    )
    monkeypatch.setattr(writer_module.outline_memory, "render_creation_feedback", lambda *a: "")
    monkeypatch.setattr(
        writer_module.compiler_rejection_log,
        "get_rejection_entries",
        AsyncMock(return_value=[{"r": "1"}, {"r": "2"}]),
    )
    monkeypatch.setattr(writer_module.compiler_rejection_log, "render_rejections", lambda s: "")
    monkeypatch.setattr(
        writer_module, "build_outline_create_prompt", AsyncMock(return_value="prompt")
    )
    monkeypatch.setattr(writer_module, "count_tokens", lambda _text: 1)
    monkeypatch.setattr(
        writer_module.api_client_manager,
        "prewarm_assistant_memory_context",
        AsyncMock(return_value=None),
    )
    generate = AsyncMock(side_effect=[_context_error(), _context_error()])
    monkeypatch.setattr(writer_module.api_client_manager, "generate_completion", generate)

    with pytest.raises(ProviderContextLengthError):
        await writer.submit_outline_create()

    assert _shed_flags(generate) == [True, False]


@pytest.mark.asyncio
async def test_construction_forwards_shed_pending_to_tool_loop(writer, monkeypatch):
    payload = {
        "needs_construction": False,
        "reasoning": "Nothing to add.",
        "section_complete": False,
    }
    monkeypatch.setattr(writer_module.outline_memory, "get_outline", AsyncMock(return_value="I. Introduction"))
    monkeypatch.setattr(writer_module.paper_memory, "get_paper", AsyncMock(return_value="Draft"))
    monkeypatch.setattr(
        writer_module.compiler_rag_manager,
        "retrieve_for_mode",
        AsyncMock(return_value=ContextPack(text="")),
    )
    monkeypatch.setattr(
        writer_module.compiler_rejection_log,
        "get_rejection_entries",
        AsyncMock(return_value=[{"r": "1"}, {"r": "2"}]),
    )
    monkeypatch.setattr(writer_module.compiler_rejection_log, "render_rejections", lambda s: "")
    monkeypatch.setattr(writer_module, "build_construction_prompt", AsyncMock(return_value="prompt"))
    monkeypatch.setattr(writer_module, "count_tokens", lambda _text: 1)
    monkeypatch.setattr(
        writer_module.api_client_manager,
        "prewarm_assistant_memory_context",
        AsyncMock(return_value=None),
    )
    tool_loop = AsyncMock(side_effect=[_context_error(), (json.dumps(payload), [], {})])
    monkeypatch.setattr(writer, "_generate_completion_with_wolfram_tool", tool_loop)

    await writer.submit_construction()

    flags = [call.kwargs["context_shed_pending"] for call in tool_loop.await_args_list]
    assert flags == [True, False]


@pytest.mark.asyncio
async def test_tool_loop_forwards_shed_pending_on_every_turn(writer, monkeypatch):
    monkeypatch.setattr(writer_module, "_wolfram_tool_available", lambda: False)
    tool_turn = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "other", "arguments": "{}"}}
                    ],
                }
            }
        ]
    }
    generate = AsyncMock(side_effect=[tool_turn, _completion("{}")])
    monkeypatch.setattr(writer_module.api_client_manager, "generate_completion", generate)

    await writer._generate_completion_with_wolfram_tool(
        task_id="comp_writer_001", initial_prompt="prompt", context_shed_pending=True
    )
    assert _shed_flags(generate) == [True, True]

    generate.reset_mock(side_effect=True)
    generate.side_effect = [_completion("{}")]
    await writer._generate_completion_with_wolfram_tool(
        task_id="comp_writer_002", initial_prompt="prompt"
    )
    assert _shed_flags(generate) == [False]


# ------------------------------------------- provider failures are never "no work"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["submit_construction", "submit_review"])
async def test_writer_raises_repair_required_failures(method, monkeypatch):
    monkeypatch.setattr(system_config, "wolfram_alpha_enabled", False)
    monkeypatch.setattr(system_config, "compiler_writer_context_window", 32000)
    monkeypatch.setattr(system_config, "compiler_writer_max_output_tokens", 2000)
    monkeypatch.setattr(writer_module.outline_memory, "get_outline", AsyncMock(return_value="OUTLINE"))
    monkeypatch.setattr(writer_module.paper_memory, "get_paper", AsyncMock(return_value="PAPER"))
    monkeypatch.setattr(
        writer_module.compiler_rag_manager,
        "retrieve_for_mode",
        AsyncMock(return_value=ContextPack(text="", source_map={}, evidence=[])),
    )
    failure = ProviderRepairRequiredError(
        provider="xai_grok_oauth",
        provider_label="xAI Grok",
        role_id="compiler_writer",
        model="grok",
        reason="spending_limit",
        message="Raise the spending limit.",
    )
    monkeypatch.setattr(
        writer_module.api_client_manager, "generate_completion", AsyncMock(side_effect=failure)
    )
    submitter = WritingSubmitter(model_name="writer", user_prompt="write it")

    with pytest.raises(ProviderRepairRequiredError):
        await getattr(submitter, method)()


def test_provider_context_rejection_is_a_context_overflow():
    from backend.compiler.core.compiler_coordinator import _classify_submitter_error

    assert _classify_submitter_error(_context_error())[0] == "Context overflow"


@pytest.mark.asyncio
async def test_untyped_transient_failure_waits_and_restarts_the_compiler(monkeypatch):
    from backend.compiler.core import compiler_coordinator as coordinator_module

    coordinator = coordinator_module.CompilerCoordinator()
    coordinator.is_running = True
    coordinator._broadcast = AsyncMock()
    failure = RuntimeError("Strict boost call failed for task t: OpenRouter connection failed")
    monkeypatch.setattr(
        coordinator_module.outline_memory, "get_outline", AsyncMock(side_effect=failure)
    )
    monkeypatch.setattr(
        coordinator_module.paper_memory, "get_paper", AsyncMock(side_effect=failure)
    )

    async def stop_while_waiting(*_args, **_kwargs):
        coordinator.is_running = False

    wait = AsyncMock(side_effect=stop_while_waiting)
    monkeypatch.setattr(
        coordinator_module.api_client_manager, "wait_for_retryable_provider_error", wait
    )

    await coordinator._main_workflow()

    wait.assert_awaited_once()
    assert "compiler_error" not in [call.args[0] for call in coordinator._broadcast.await_args_list]
