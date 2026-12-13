"""Supercharge runs successive validator-accepted answers, one after another."""
from __future__ import annotations

import json

import pytest

from backend.shared.api_client_manager import APIClientManager
from backend.shared.models import ModelConfig
from backend.shared.supercharge import (
    KEEP_KEY,
    SuperchargeRejection,
    build_step_instruction,
    is_keep_request,
    normalize_acceptance_depth,
    parse_validation,
    supercharge_validator_candidates,
)
from backend.shared.model_output_contract import ModelOutputContractError


def _reply(text: str, *, prompt_tokens: int = 10, completion_tokens: int = 5) -> dict:
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _decision(accept: bool, reasoning: str = "ok") -> dict:
    return _reply(json.dumps({"decision": "accept" if accept else "reject", "reasoning": reasoning}))


def _manager(depth: int = 3, *, context_window: int = 64000) -> APIClientManager:
    manager = APIClientManager()
    manager.configure_role(
        "aggregator_submitter_1",
        ModelConfig(
            provider="openrouter",
            model_id="role/model",
            context_window=context_window,
            max_output_tokens=512,
            supercharge_enabled=True,
            supercharge_acceptance_depth=depth,
        ),
    )
    manager.configure_role(
        "aggregator_validator",
        ModelConfig(provider="openrouter", model_id="validator/model", context_window=64000, max_output_tokens=512),
    )
    return manager


def _script(manager: APIClientManager, role_replies: list, validator_replies: list) -> list:
    calls: list = []
    role_iter = iter(role_replies)
    validator_iter = iter(validator_replies)

    async def fake_once(*, task_id, role_id, messages, **kwargs):
        calls.append({"task_id": task_id, "role_id": role_id, "messages": messages, "kwargs": kwargs})
        if role_id == "aggregator_validator":
            return next(validator_iter)
        return next(role_iter)

    manager._generate_completion_once = fake_once  # type: ignore[method-assign]
    return calls


async def _run(manager: APIClientManager) -> dict:
    return await manager._generate_supercharged_completion(
        task_id="agg_sub1_001",
        role_id="aggregator_submitter_1",
        model="role/model",
        messages=[{"role": "user", "content": "Solve the task."}],
        role_config=manager._role_model_configs["aggregator_submitter_1"],
    )


@pytest.mark.asserts_law("supercharge_creativity.routing_separation")
@pytest.mark.asyncio
async def test_steps_run_in_order_until_depth_answers_are_accepted():
    manager = _manager(depth=3)
    calls = _script(
        manager,
        [_reply("answer one"), _reply("answer two"), _reply("answer three"), _reply("answer four")],
        [_decision(True), _decision(False, "Step two drops the bound."), _decision(True), _decision(True)],
    )

    response = await _run(manager)

    assert manager._response_text(response) == "answer four"
    order = [(call["role_id"], call["task_id"]) for call in calls]
    assert order == [
        ("aggregator_submitter_1", "agg_sub1_001_supercharge_step_1"),
        ("aggregator_validator", "agg_sub1_001_supercharge_validation_1"),
        ("aggregator_submitter_1", "agg_sub1_001_supercharge_step_2"),
        ("aggregator_validator", "agg_sub1_001_supercharge_validation_2"),
        ("aggregator_submitter_1", "agg_sub1_001_supercharge_step_3"),
        ("aggregator_validator", "agg_sub1_001_supercharge_validation_3"),
        ("aggregator_submitter_1", "agg_sub1_001_supercharge_step_4"),
        ("aggregator_validator", "agg_sub1_001_supercharge_validation_4"),
    ]
    # Step 3 sees the current accepted answer and the rejected attempt with its feedback.
    step_three = calls[4]["messages"][-1]["content"]
    assert "answer one" in step_three
    assert "answer two" in step_three
    assert "Step two drops the bound." in step_three
    metadata = manager.extract_call_metadata(response)
    assert metadata["supercharge_acceptance_depth"] == 3
    assert metadata["supercharge_validator_role"] == "aggregator_validator"
    assert manager.extract_call_usage(response) == {"model_calls": 4, "input_tokens": 40, "output_tokens": 20}


@pytest.mark.asyncio
async def test_keep_counts_as_an_accepted_answer_and_returns_the_kept_answer():
    manager = _manager(depth=3)
    keep = _reply(json.dumps({KEEP_KEY: True}))
    calls = _script(
        manager,
        [_reply("first answer"), keep, keep, keep],
        [_decision(True), _decision(False, "Tighten the second claim."), _decision(True), _decision(True)],
    )

    response = await _run(manager)

    assert manager._response_text(response) == "first answer"
    validation_prompts = [c["messages"][0]["content"] for c in calls if c["role_id"] == "aggregator_validator"]
    assert "ASKS TO KEEP THE CURRENT ACCEPTED ANSWER" in validation_prompts[1]
    # The rejected keep's feedback reaches the next step.
    assert "Tighten the second claim." in calls[4]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_depth_one_is_a_single_validated_answer():
    manager = _manager(depth=1)
    calls = _script(manager, [_reply("only answer")], [_decision(True)])
    response = await _run(manager)
    assert manager._response_text(response) == "only answer"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_feedback_shows_only_the_newest_five_rejections():
    manager = _manager(depth=1)
    role_replies = [_reply(f"attempt {index}") for index in range(1, 8)]
    validator_replies = [_decision(False, f"feedback {index}") for index in range(1, 7)] + [_decision(True)]
    calls = _script(manager, role_replies, validator_replies)

    await _run(manager)

    last_step = [c for c in calls if c["role_id"] == "aggregator_submitter_1"][-1]["messages"][-1]["content"]
    assert "feedback 1" not in last_step
    for index in range(2, 7):
        assert f"feedback {index}" in last_step
        assert f"attempt {index}" in last_step


@pytest.mark.asyncio
async def test_oldest_feedback_is_dropped_first_when_the_prompt_does_not_fit():
    manager = _manager(depth=1, context_window=3200)
    big = "word " * 800
    role_replies = [_reply(f"attempt {index} {big}") for index in range(1, 5)]
    validator_replies = [_decision(False, f"feedback {index}") for index in range(1, 4)] + [_decision(True)]
    calls = _script(manager, role_replies, validator_replies)

    await _run(manager)

    last_step = [c for c in calls if c["role_id"] == "aggregator_submitter_1"][-1]["messages"][-1]["content"]
    assert "feedback 3" in last_step
    assert "feedback 2" in last_step
    assert "feedback 1" not in last_step


@pytest.mark.asyncio
async def test_validator_contract_failure_retries_then_asks_again_without_rejecting():
    manager = _manager(depth=1)
    calls = _script(
        manager,
        [_reply("answer")],
        [_reply("not json"), _reply("still not json"), _reply("nope"), _decision(True)],
    )
    response = await _run(manager)
    assert manager._response_text(response) == "answer"
    validator_tasks = [c["task_id"] for c in calls if c["role_id"] == "aggregator_validator"]
    assert validator_tasks == [
        "agg_sub1_001_supercharge_validation_1",
        "agg_sub1_001_supercharge_validation_1_retry",
        "agg_sub1_001_supercharge_validation_1_reask_2",
        "agg_sub1_001_supercharge_validation_1_reask_2_retry",
    ]
    # Only one role call: contract failures never become rejections.
    assert sum(1 for c in calls if c["role_id"] == "aggregator_submitter_1") == 1


@pytest.mark.asyncio
async def test_empty_first_reply_is_returned_to_the_caller_unvalidated():
    manager = _manager(depth=3)
    calls = _script(manager, [_reply("")], [])
    response = await _run(manager)
    assert manager._response_text(response) == ""
    assert [c["role_id"] for c in calls] == ["aggregator_submitter_1"]


@pytest.mark.asyncio
async def test_every_call_keeps_the_role_temperature_and_one_boost_decision():
    manager = _manager(depth=2)
    calls = _script(manager, [_reply("a"), _reply("b")], [_decision(True), _decision(True)])
    await _run(manager)
    role_calls = [c for c in calls if c["role_id"] == "aggregator_submitter_1"]
    assert {c["kwargs"].get("temperature_variant") for c in role_calls} == {0}
    assert all(c["kwargs"]["_moto_consume_boost_count"] is False for c in calls)


def test_validator_routing_maps_roles_to_their_workflow_validator():
    assert supercharge_validator_candidates("aggregator_submitter_3") == ("aggregator_validator",)
    assert supercharge_validator_candidates("aggregator_validator") == ()
    assert supercharge_validator_candidates("compiler_writer") == ("compiler_validator",)
    assert supercharge_validator_candidates("autonomous_certainty_assessor") == (
        "autonomous_certainty_assessor_validator",
    )
    assert supercharge_validator_candidates("autonomous_proof_formalization_brainstorm_competition_2_ab12cd")[0] == (
        "autonomous_proof_candidate_list_validator_brainstorm"
    )
    assert supercharge_validator_candidates("autonomous_proof_prune_proposer_manual_x_1") == (
        "autonomous_proof_prune_validator_manual_x_1",
    )
    assert supercharge_validator_candidates("leanoj_brainstorm_submitter_2") == ("leanoj_brainstorm_validator",)
    assert supercharge_validator_candidates("paper_critic") == ()


def test_unconfigured_validator_falls_back_to_the_role_itself():
    manager = APIClientManager()
    manager.configure_role(
        "compiler_writer",
        ModelConfig(provider="openrouter", model_id="m", context_window=4096, max_output_tokens=512),
    )
    assert manager._supercharge_validator_role("compiler_writer") == "compiler_writer"


def test_keep_signal_and_validation_contract():
    assert is_keep_request(json.dumps({KEEP_KEY: True}))
    assert is_keep_request("SUPERCHARGE_KEEP_CURRENT_ANSWER")
    assert not is_keep_request(json.dumps({KEEP_KEY: True, "other": 1}))
    assert not is_keep_request("a real answer")
    assert parse_validation('{"decision": "Accept", "reasoning": "fine"}', role="r") == (True, "fine")
    with pytest.raises(ModelOutputContractError):
        parse_validation('{"decision": "maybe", "reasoning": ""}', role="r")
    assert normalize_acceptance_depth("7") == 7
    assert normalize_acceptance_depth(0) == 3
    first = build_step_instruction(accepted_count=0, depth=3, current_answer=None, feedback=())
    assert KEEP_KEY not in first
    later = build_step_instruction(
        accepted_count=1,
        depth=3,
        current_answer="current",
        feedback=(SuperchargeRejection(2, "answer", "tried", "fix it"),),
    )
    assert KEEP_KEY in later and "fix it" in later and "tried" in later


@pytest.mark.asyncio
async def test_a_cut_off_first_reply_returns_to_the_caller_for_its_truncation_handling():
    manager = _manager(depth=3)
    cut_off = {"choices": [{"message": {"content": '{"partial": "ans'}, "finish_reason": "length"}]}
    calls = _script(manager, [cut_off], [])
    response = await _run(manager)
    assert response is cut_off
    assert [c["role_id"] for c in calls] == ["aggregator_submitter_1"]


@pytest.mark.asyncio
async def test_long_answers_reach_the_validator_whole():
    manager = _manager(depth=1, context_window=200000)
    long_answer = "x" * 30000 + " END-OF-ANSWER"
    calls = _script(manager, [_reply(long_answer)], [_decision(True)])
    await _run(manager)
    validation = [c for c in calls if c["role_id"] == "aggregator_validator"][0]["messages"][0]["content"]
    assert "END-OF-ANSWER" in validation
    assert "truncated" not in validation


@pytest.mark.asyncio
async def test_the_validator_never_sees_assistant_memory():
    from backend.shared.master_proof_context import ASSISTANT_MEMORY_END, ASSISTANT_MEMORY_START

    manager = _manager(depth=1)
    calls = _script(manager, [_reply("answer")], [_decision(True)])
    await manager._generate_supercharged_completion(
        task_id="agg_sub1_001",
        role_id="aggregator_submitter_1",
        model="role/model",
        messages=[{
            "role": "user",
            "content": f"Solve the task.\n\n{ASSISTANT_MEMORY_START} SECRET-PACK {ASSISTANT_MEMORY_END}",
        }],
        role_config=manager._role_model_configs["aggregator_submitter_1"],
    )
    validation = [c for c in calls if c["role_id"] == "aggregator_validator"][0]["messages"][0]["content"]
    assert "Solve the task." in validation
    assert "SECRET-PACK" not in validation


@pytest.mark.asyncio
async def test_a_task_too_large_for_the_validator_is_shortened_not_fatal():
    manager = APIClientManager()
    manager.configure_role(
        "aggregator_submitter_1",
        ModelConfig(
            provider="openrouter", model_id="role/model", context_window=64000, max_output_tokens=512,
            supercharge_enabled=True, supercharge_acceptance_depth=1,
        ),
    )
    manager.configure_role(
        "aggregator_validator",
        ModelConfig(provider="openrouter", model_id="validator/model", context_window=4000, max_output_tokens=512),
    )
    calls = _script(manager, [_reply("answer")], [_decision(True)])
    huge_task = "ROLE-INSTRUCTIONS " + "context " * 8000 + " FINAL-FORMAT-REMINDER"
    response = await manager._generate_supercharged_completion(
        task_id="agg_sub1_001",
        role_id="aggregator_submitter_1",
        model="role/model",
        messages=[{"role": "user", "content": huge_task}],
        role_config=manager._role_model_configs["aggregator_submitter_1"],
    )
    assert manager._response_text(response) == "answer"
    validation = [c for c in calls if c["role_id"] == "aggregator_validator"][0]["messages"][0]["content"]
    assert "ROLE-INSTRUCTIONS" in validation and "FINAL-FORMAT-REMINDER" in validation
    assert "not shown here" in validation
