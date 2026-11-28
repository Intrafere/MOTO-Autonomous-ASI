"""Proof callers tell the router whether a context rejection can still be shed.

``_moto_context_shed_pending`` is True while a smaller retry projection remains
and False on the caller's last (smallest) projection, so the router uses a
local fallback only for that last projection.
"""

import json
from types import SimpleNamespace

import pytest

import backend.autonomous.agents.master_proof_agent as master_module
import backend.autonomous.agents.proof_formalization_agent as formalization_module
import backend.autonomous.agents.proof_identification_agent as identification_module
from backend.autonomous.agents.master_proof_agent import (
    MasterProofAgent,
    MasterProofContextOverflow,
    MasterProofSubmission,
)
from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
from backend.autonomous.agents.proof_identification_agent import ProofIdentificationAgent
from backend.shared.models import ProofAttemptFeedback, ProofCandidate
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRouteIdentity,
)


def _rejection() -> ProviderContextLengthError:
    return ProviderContextLengthError(
        "provider context limit",
        route=ProviderRouteIdentity(provider="openrouter", model="model"),
    )


class _RecordingCompletion:
    """Rejects the first ``reject_first`` calls, then answers with ``content``."""

    def __init__(self, *, reject_first: int, content: str):
        self.reject_first = reject_first
        self.content = content
        self.flags: list[bool] = []
        self.prompts: list[str] = []

    async def __call__(self, **kwargs):
        self.flags.append(kwargs["_moto_context_shed_pending"])
        self.prompts.append(kwargs["messages"][0]["content"])
        if len(self.flags) <= self.reject_first:
            raise _rejection()
        return {"choices": [{"message": {"content": self.content}}]}


def _feedback(index: int) -> ProofAttemptFeedback:
    return ProofAttemptFeedback(
        attempt=index,
        theorem_id="target",
        error_output=f"FEEDBACK_{index}",
        strategy="full_script",
        success=False,
    )


@pytest.mark.asyncio
async def test_formalization_flag_is_true_until_only_the_newest_attempt_remains(monkeypatch):
    completion = _RecordingCompletion(reject_first=2, content="{}")
    monkeypatch.setattr(
        formalization_module.api_client_manager, "generate_completion", completion
    )
    agent = ProofFormalizationAgent(
        model_id="model", context_window=200_000, max_output_tokens=1000, role_id="proof-test"
    )

    def build(entries):
        return "|".join(entry.error_output for entry in entries)

    attempts = tuple(_feedback(index) for index in range(1, 4))
    await agent._generate_with_feedback_retries(
        prompt=build(attempts),
        retained_attempts=attempts,
        build_prompt=build,
        max_input_tokens=100_000,
        task_id="proof_form_000",
        role_id="proof-test",
    )

    assert completion.flags == [True, True, False]
    assert completion.prompts[-1] == "FEEDBACK_3"


@pytest.mark.asyncio
async def test_formalization_last_projection_rejection_reaches_the_caller(monkeypatch):
    completion = _RecordingCompletion(reject_first=10, content="{}")
    monkeypatch.setattr(
        formalization_module.api_client_manager, "generate_completion", completion
    )
    agent = ProofFormalizationAgent(
        model_id="model", context_window=200_000, max_output_tokens=1000, role_id="proof-test"
    )

    with pytest.raises(ProviderContextLengthError):
        await agent._generate_with_feedback_retries(
            prompt="FEEDBACK_1",
            retained_attempts=(_feedback(1),),
            build_prompt=lambda entries: "|".join(e.error_output for e in entries),
            max_input_tokens=100_000,
        )

    assert completion.flags == [False]


@pytest.mark.asyncio
async def test_master_proof_flag_tracks_retained_feedback(monkeypatch):
    answer = json.dumps(
        {"action": "submit_proof", "lean_code": "lemma a : True := by trivial", "reasoning": "r"}
    )
    completion = _RecordingCompletion(reject_first=2, content=answer)
    monkeypatch.setattr(master_module.api_client_manager, "generate_completion", completion)
    agent = MasterProofAgent("model", 200_000, 100, "role")

    result = await agent._attempt(
        candidate=ProofCandidate(theorem_id="target", statement="True"),
        attempt_number=4,
        prior_attempts=[_feedback(index) for index in range(1, 4)],
        build_prompt=lambda entries, text: text + "|" + "|".join(e.error_output for e in entries),
        user_prompt="prompt",
        parse=lambda data: MasterProofSubmission(lean_code=str(data.get("lean_code", ""))),
    )

    assert isinstance(result, MasterProofSubmission)
    assert completion.flags == [True, True, False]
    assert "FEEDBACK_2" not in completion.prompts[-1]
    assert "FEEDBACK_3" in completion.prompts[-1]


@pytest.mark.asyncio
async def test_master_proof_single_feedback_entry_is_the_last_projection(monkeypatch):
    completion = _RecordingCompletion(reject_first=10, content="{}")
    monkeypatch.setattr(master_module.api_client_manager, "generate_completion", completion)
    agent = MasterProofAgent("model", 200_000, 100, "role")

    with pytest.raises(MasterProofContextOverflow):
        await agent._attempt(
            candidate=ProofCandidate(theorem_id="target", statement="True"),
            attempt_number=2,
            prior_attempts=[_feedback(1)],
            build_prompt=lambda entries, text: text + "|" + "|".join(e.error_output for e in entries),
            user_prompt="prompt",
            parse=lambda data: MasterProofSubmission(lean_code=""),
        )

    assert completion.flags == [False]



def _prompt_with_library() -> str:
    from backend.autonomous.prompts.proof_prompts import (
        VERIFIED_PROOF_LIBRARY_END,
        VERIFIED_PROOF_LIBRARY_START,
    )

    return "\n".join(
        ["prompt", VERIFIED_PROOF_LIBRARY_START, "LIBRARY_BODY", VERIFIED_PROOF_LIBRARY_END]
    )


@pytest.mark.asyncio
async def test_master_proof_rejection_drops_library_before_any_feedback(monkeypatch):
    answer = json.dumps(
        {"action": "submit_proof", "lean_code": "lemma a : True := by trivial", "reasoning": "r"}
    )
    completion = _RecordingCompletion(reject_first=1, content=answer)
    monkeypatch.setattr(master_module.api_client_manager, "generate_completion", completion)
    agent = MasterProofAgent("model", 200_000, 100, "role")

    result = await agent._attempt(
        candidate=ProofCandidate(theorem_id="target", statement="True"),
        attempt_number=4,
        prior_attempts=[_feedback(index) for index in range(1, 4)],
        build_prompt=lambda entries, text: text + "|" + "|".join(e.error_output for e in entries),
        user_prompt=_prompt_with_library(),
        parse=lambda data: MasterProofSubmission(lean_code=str(data.get("lean_code", ""))),
    )

    assert isinstance(result, MasterProofSubmission)
    assert completion.flags == [True, True]
    assert "LIBRARY_BODY" in completion.prompts[0]
    assert "LIBRARY_BODY" not in completion.prompts[1]
    for index in range(1, 4):
        assert f"FEEDBACK_{index}" in completion.prompts[1]


@pytest.mark.asyncio
async def test_master_proof_single_entry_with_library_can_still_shrink(monkeypatch):
    completion = _RecordingCompletion(reject_first=10, content="{}")
    monkeypatch.setattr(master_module.api_client_manager, "generate_completion", completion)
    agent = MasterProofAgent("model", 200_000, 100, "role")

    with pytest.raises(MasterProofContextOverflow):
        await agent._attempt(
            candidate=ProofCandidate(theorem_id="target", statement="True"),
            attempt_number=2,
            prior_attempts=[_feedback(1)],
            build_prompt=lambda entries, text: text + "|" + "|".join(e.error_output for e in entries),
            user_prompt=_prompt_with_library(),
            parse=lambda data: MasterProofSubmission(lean_code=""),
        )

    assert completion.flags == [True, False]
    assert "LIBRARY_BODY" not in completion.prompts[1]
    assert "FEEDBACK_1" in completion.prompts[1]

class _FakeIdentificationManager:
    def __init__(self, completion: _RecordingCompletion):
        self.generate_completion = completion

    async def prewarm_assistant_memory_context(self, **_kwargs):
        return ""


@pytest.mark.asyncio
async def test_identification_flag_is_false_only_when_every_stream_is_at_its_newest(monkeypatch):
    # Two round-memory entries and two rejection entries: two sheds remain.
    completion = _RecordingCompletion(
        reject_first=2,
        content=json.dumps({"has_provable_theorems": False, "theorems": []}),
    )
    monkeypatch.setattr(
        identification_module, "api_client_manager", _FakeIdentificationManager(completion)
    )
    monkeypatch.setattr(
        identification_module,
        "rag_config",
        SimpleNamespace(get_available_input_tokens=lambda *_args: 1_000_000, context_buffer_tokens=0),
    )
    agent = ProofIdentificationAgent(
        model_id="model",
        context_window=2_000_000,
        max_output_tokens=1000,
        role_id="autonomous_proof_identification_test",
    )

    await agent.identify_candidates(
        user_research_prompt="Solve the prompt.",
        source_type="brainstorm",
        source_id="topic_001",
        source_content="Source content.",
        proof_round_index=3,
        proof_max_rounds=0,
        prior_round_results=(
            "Round 1: 1/1 candidates verified, 0 novel.\n- MEMORY_1",
            "Round 2: 1/1 candidates verified, 0 novel.\n- MEMORY_2",
        ),
        candidate_list_rejection_feedback_entries=("REJECTION_1", "REJECTION_2"),
    )

    assert completion.flags == [True, True, False]
    final = completion.prompts[-1]
    assert "MEMORY_1" not in final and "MEMORY_2" in final
    assert "REJECTION_1" not in final and "REJECTION_2" in final


@pytest.mark.asyncio
async def test_leanoj_flag_is_false_once_no_smaller_projection_remains(monkeypatch):
    import backend.leanoj.core.leanoj_coordinator as leanoj_module
    from backend.leanoj.core.leanoj_coordinator import LeanOJCoordinator, LeanOJRoleConfig

    completion = _RecordingCompletion(reject_first=2, content='{"decision": "accept"}')
    monkeypatch.setattr(leanoj_module.api_client_manager, "generate_completion", completion)
    coordinator = LeanOJCoordinator()
    coordinator._running = True

    result = await coordinator._call_json(
        LeanOJRoleConfig(model_id="test-model", context_window=8192, max_output_tokens=1024),
        "leanoj_final",
        "leanoj_final_solver",
        "prompt with three feedback entries",
        context_rejection_prompts=["prompt with two entries", "prompt with newest entry"],
    )

    assert result["decision"] == "accept"
    assert completion.flags == [True, True, False]
    assert completion.prompts[-1] == "prompt with newest entry"
