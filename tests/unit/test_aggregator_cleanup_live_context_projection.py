"""Aggregator cleanup review sees the owning-run proof live-context projection.

Pruned linked inline Lean-proof submissions and the proof appendix stay out of
cleanup review and removal-validation prompts, while each remaining submission
keeps its canonical number so removal targets the canonical entry.
"""

import json

import pytest

from backend.aggregator.agents import validator as validator_module
from backend.aggregator.agents.validator import ValidatorAgent
from backend.aggregator.memory.shared_training import SharedTrainingMemory


APPENDIX = (
    "=== PROOFS GENERATED FROM THIS BRAINSTORM (Lean 4 Verified) ===\n"
    "appendix sentinel"
)


def _memory() -> SharedTrainingMemory:
    memory = SharedTrainingMemory()
    memory.insights = [
        {"content": "ordinary sentinel one", "timestamp": "t1", "number": 1},
        {
            "content": "[LEAN 4 VERIFIED BRAINSTORM PROOF]\npruned inline sentinel",
            "timestamp": "t2",
            "number": 2,
        },
        {"content": "ordinary sentinel three", "timestamp": "t3", "number": 3},
    ]
    memory.submission_count = 3
    memory.proof_appendix = APPENDIX
    return memory


class _ProofDatabase:
    async def get_all_proofs(self):
        return [
            {
                "source_type": "brainstorm",
                "source_id": "manual_aggregator",
                "theorem_id": "brainstorm_submission_2",
                "live_context_status": "pruned",
                "live_context_owner_run_id": "run_owner",
            }
        ]


class _Coordinator:
    def __init__(self, memory: SharedTrainingMemory) -> None:
        self.memory = memory

    async def get_projected_shared_training_content(self, *, formatted: bool = False) -> str:
        return await self.memory.get_model_context_content(
            proof_database=_ProofDatabase(),
            requesting_run_id="run_owner",
            source_id="manual_aggregator",
            formatted=formatted,
        )


def _validator(memory: SharedTrainingMemory) -> ValidatorAgent:
    agent = ValidatorAgent(
        model_name="fake-model",
        user_prompt="user prompt",
        user_files_content={},
    )
    agent.coordinator = _Coordinator(memory)
    return agent


def _response(payload: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(payload)}}]}


@pytest.fixture
def captured(monkeypatch):
    memory = _memory()
    calls = {"allocated": [], "prompts": [], "memory": memory}

    async def allocate(**kwargs):
        calls["allocated"].append(kwargs["all_submissions_formatted"])
        return {"rag_context": None, "submissions_ragged": False}

    monkeypatch.setattr(validator_module, "shared_training_memory", memory)
    monkeypatch.setattr(
        validator_module.context_allocator, "validator_context_window", 131072
    )
    monkeypatch.setattr(
        validator_module.rag_config, "validator_max_output_tokens", 8192
    )
    monkeypatch.setattr(
        validator_module.context_allocator,
        "allocate_cleanup_review_context",
        allocate,
    )
    return calls


def _patch_completion(monkeypatch, calls, payload):
    async def generate_completion(**kwargs):
        calls["prompts"].append(kwargs["messages"][0]["content"])
        return _response(payload)

    monkeypatch.setattr(
        validator_module.api_client_manager,
        "generate_completion",
        generate_completion,
    )


@pytest.mark.asyncio
async def test_cleanup_review_uses_projection_with_canonical_numbers(monkeypatch, captured):
    _patch_completion(
        monkeypatch,
        captured,
        {"should_remove": True, "submission_number": 3, "reasoning": "redundant"},
    )
    agent = _validator(captured["memory"])

    proposal = await agent.perform_cleanup_review()

    shown = captured["allocated"][0]
    prompt = captured["prompts"][0]
    for text in (shown, prompt):
        assert "pruned inline sentinel" not in text
        assert "appendix sentinel" not in text
        assert "SUBMISSION #2 |" not in text
        assert "SUBMISSION #1 |" in text
        assert "SUBMISSION #3 |" in text
    assert proposal == {"submission_number": 3, "reasoning": "redundant"}
    # The proposed number names the same canonical entry the cleanup removes.
    assert (
        await captured["memory"].get_submission_content(3)
        == "ordinary sentinel three"
    )


@pytest.mark.asyncio
async def test_cleanup_review_refuses_hidden_pruned_submission(monkeypatch, captured):
    _patch_completion(
        monkeypatch,
        captured,
        {"should_remove": True, "submission_number": 2, "reasoning": "redundant"},
    )
    agent = _validator(captured["memory"])

    assert await agent.perform_cleanup_review() is None
    assert len(captured["memory"].insights) == 3


@pytest.mark.asyncio
async def test_removal_validation_uses_projection(monkeypatch, captured):
    _patch_completion(
        monkeypatch,
        captured,
        {"decision": "accept", "reasoning": "fine"},
    )
    agent = _validator(captured["memory"])

    approved = await agent.validate_removal(
        submission_number=3,
        submission_content="ordinary sentinel three",
        removal_reasoning="redundant",
    )

    assert approved is True
    shown = captured["allocated"][0]
    prompt = captured["prompts"][0]
    for text in (shown, prompt):
        assert "pruned inline sentinel" not in text
        assert "appendix sentinel" not in text
        assert "SUBMISSION #1 |" in text


@pytest.mark.asyncio
async def test_cleanup_without_coordinator_strips_proof_appendix(monkeypatch, captured):
    _patch_completion(
        monkeypatch,
        captured,
        {"should_remove": False, "submission_number": None, "reasoning": "keep"},
    )
    agent = ValidatorAgent(
        model_name="fake-model",
        user_prompt="user prompt",
        user_files_content={},
    )

    assert await agent.perform_cleanup_review() is None
    assert "appendix sentinel" not in captured["allocated"][0]
    assert "SUBMISSION #2 |" in captured["allocated"][0]
