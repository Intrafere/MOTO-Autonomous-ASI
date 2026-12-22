"""A reply cut off mid-thinking must never reach retries, Supercharge steps, or validators as an answer."""
from unittest.mock import AsyncMock, patch

import pytest

from backend.shared.api_client_manager import APIClientManager
from backend.shared.json_parser import (
    RETRY_CONTEXT_EMPTY_PLACEHOLDER,
    sanitize_model_output_for_retry_context,
)
from backend.shared.models import ModelConfig
from backend.shared.response_extraction import extract_message_text

UNFINISHED_THOUGHT = "PRIVATE-THOUGHT: first consider the lemma about"


def _cut_off_response():
    return {
        "model": "test-model",
        "choices": [{
            "finish_reason": "length",
            "message": {"role": "assistant", "content": "", "reasoning": UNFINISHED_THOUGHT},
        }],
    }


def _manager(role_id, *, supercharge_enabled=False):
    manager = APIClientManager()
    manager.configure_role(role_id, ModelConfig(
        provider="openrouter", model_id="test-model",
        context_window=4096, max_output_tokens=512,
        supercharge_enabled=supercharge_enabled,
    ))
    # Hand a cut-off reply straight back to its caller, which is what these tests
    # check; by default it is resent with the answer-sooner note until an answer arrives.
    manager.OUTPUT_CUT_OFF_NOTE_RETRIES = 0
    return manager


async def _no_assistant_memory(**kwargs):
    return kwargs["messages"], ""


@pytest.mark.asyncio
async def test_cut_off_reply_reaches_callers_and_retry_context_without_thinking():
    role_id = "aggregator_submitter_1"
    manager = _manager(role_id)
    with patch.object(manager, "_generate_completion_once_routed", new=AsyncMock(return_value=_cut_off_response())):
        response = await manager._generate_completion_once(
            task_id="cut_off_test", role_id=role_id, model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )

    # Agents read the message directly, exactly as the aggregator submitter does.
    llm_output = extract_message_text(response["choices"][0]["message"])
    assert llm_output == ""
    assert sanitize_model_output_for_retry_context(llm_output) == RETRY_CONTEXT_EMPTY_PLACEHOLDER


def _answer(content):
    return {"model": "test-model", "choices": [{"finish_reason": "stop", "message": {"content": content}}]}


@pytest.mark.asyncio
async def test_supercharge_steps_and_validator_never_see_unfinished_thinking():
    role_id = "aggregator_submitter_1"
    manager = _manager(role_id, supercharge_enabled=True)
    manager.configure_role("aggregator_validator", ModelConfig(
        provider="openrouter", model_id="validator-model",
        context_window=4096, max_output_tokens=512,
    ))
    role_config = manager._role_model_configs[role_id].model_copy(update={"supercharge_acceptance_depth": 2})
    manager.configure_role(role_id, role_config)
    accept = _answer('{"decision": "accept", "reasoning": "sound"}')
    # One accepted answer, then a reply cut off mid-thinking, then a usable answer.
    routed = AsyncMock(side_effect=[
        _answer("first answer"), accept,
        _cut_off_response(),
        _answer("second answer"), accept,
    ])
    with patch.object(manager, "_maybe_add_assistant_memory_context", new=_no_assistant_memory), \
            patch.object(manager, "_generate_completion_once_routed", new=routed):
        response = await manager.generate_completion(
            task_id="supercharge_cut_off_test", role_id=role_id, model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )

    assert manager._response_text(response) == "second answer"
    assert routed.await_count == 5
    later_calls = [call.kwargs["messages"] for call in routed.await_args_list[3:]]
    for messages in later_calls:
        assert all(UNFINISHED_THOUGHT not in str(message.get("content")) for message in messages)
    # The cut-off reply came back to the role as an unusable attempt, never as its text.
    assert "could not be reviewed" in str(later_calls[0][-1]["content"])
