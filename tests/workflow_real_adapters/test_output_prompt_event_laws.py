"""Output, prompt and event laws observed on real coordinators, agents and routes.

Model replies, the per-candidate Lean pipeline and proof registration are the only
fakes; each test names the ones it uses.
"""
from __future__ import annotations

import asyncio
import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.aggregator.agents import submitter as submitter_module
from backend.aggregator.agents.submitter import SubmitterAgent
from backend.aggregator.core.context_allocator import ContextAllocationError, ContextAllocator
from backend.api.routes import proofs as proofs_route
from backend.api.routes import websocket as websocket_route
from backend.autonomous.agents.proof_candidate_list_validator import (
    ProofCandidateListValidator,
)
from backend.autonomous.core import proof_verification_stage as stage_module
from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
from backend.autonomous.core.proof_verification_stage import (
    ProofVerificationStage,
    _LeanVerificationOutcome,
)
from backend.shared.config import system_config
from backend.shared.lean_proof_integrity import LeanProofIntegrityResult
from backend.shared.models import (
    ProofAttemptFeedback,
    ProofCandidate,
    ProofCandidateListValidation,
    ProofCandidateNoveltyDecision,
    ProofCheckRequest,
)
from tests.workflow_harness.invariant_catalog import assert_invariant
from tests.workflow_harness.model import WorkflowMode, WorkflowPhase
from tests.workflow_harness.real_adapters.observed_state import RealWorkflowObservation
from tests.workflow_harness.real_adapters.source_tagged_rag import SourceTaggedRagIndex
from tests.workflow_real_adapters import test_proof_pruning_laws as pruning_laws
from tests.workflow_real_adapters.test_build_07_proof_loop_lifecycle import (
    _proof_loop_environment,
)

# The package attribute of this name is the coordinator singleton, not the module.
coordinator_module = import_module("backend.autonomous.core.autonomous_coordinator")


@pytest.fixture
def approve_candidate_lists(monkeypatch):
    """The pre-Lean list Validator approves every candidate (model reply fake)."""

    async def approve(_self, *, candidates, **_kwargs):
        return ProofCandidateListValidation(
            results=[
                ProofCandidateNoveltyDecision(
                    theorem_id=candidate.theorem_id,
                    decision="approve_novel",
                    reasoning="Approved for this adapter test.",
                )
                for candidate in candidates
            ],
            feedback="All candidates are approved.",
        )

    monkeypatch.setattr(ProofCandidateListValidator, "validate", approve)


@pytest.mark.asserts_law("outputs.papers_only_skips_proof_work", checker=True)
@pytest.mark.asyncio
async def test_papers_only_autonomous_run_does_no_proof_model_or_tool_work(monkeypatch, tmp_path):
    observation = RealWorkflowObservation(
        runtime_root=tmp_path,
        mode=WorkflowMode.AUTONOMOUS,
        phase=WorkflowPhase.BRAINSTORM_PROOF,
        allow_mathematical_proofs=False,
        allow_research_papers=True,
    )
    observation.lean.enabled = True
    observation.smt.enabled = True

    class CountingProofStage:
        """Every Lean and SMT call of a checkpoint goes through the proof stage."""

        async def run(self, **_kwargs):
            observation.lean.run()
            observation.smt.run()
            raise AssertionError("a papers-only run must not start the proof stage")

    # Lean and SMT are available, so only the run's Allowed Outputs can skip proofs.
    monkeypatch.setattr(system_config, "lean4_enabled", True)
    monkeypatch.setattr(system_config, "smt_enabled", True)
    model_call = AsyncMock()
    monkeypatch.setattr(coordinator_module.api_client_manager, "generate_completion", model_call)
    monkeypatch.setattr(
        coordinator_module.brainstorm_memory,
        "get_metadata",
        AsyncMock(return_value=SimpleNamespace(topic_prompt="Topic", submission_count=7)),
    )
    monkeypatch.setattr(coordinator_module.research_metadata, "clear_proof_checkpoint", AsyncMock())

    coordinator = AutonomousCoordinator()
    coordinator._proof_verification_stage = CountingProofStage()
    coordinator._allow_mathematical_proofs = False
    coordinator._allow_research_papers = True
    coordinator._running = True
    coordinator._current_topic_id = "topic-1"
    coordinator._user_research_prompt = "Explain the mechanism."
    coordinator._base_user_research_prompt = "Explain the mechanism."
    coordinator._submitter_configs = [SimpleNamespace(model_id="model-a")]
    coordinator._save_workflow_state = AsyncMock()
    coordinator._recover_brainstorm_acceptance_count = AsyncMock(return_value=7)
    coordinator._get_brainstorm_model_context = AsyncMock(return_value="Proof-bearing brainstorm.")

    # The startup framing gate, both proof checkpoints and the completed-brainstorm handoff.
    await coordinator._run_proof_framing_gate()
    for source_type, source_id in (("brainstorm", "topic-1"), ("paper", "paper-1")):
        assert (
            await coordinator._run_proof_verification(
                "Proof-bearing source.", source_type, source_id, source_title="Source"
            )
            == "complete"
        )
    assert await coordinator._run_brainstorm_completion_proofs() == "complete"

    model_call.assert_not_awaited()
    assert coordinator._proof_framing_active is False
    assert observation.lean.requests == 0 and observation.smt.requests == 0
    assert_invariant(observation, "outputs.papers_only_skips_proof_work")


@pytest.mark.asserts_law("events.proof_verified_after_registration", checker=True)
@pytest.mark.asyncio
async def test_proof_verified_is_emitted_only_after_registration_and_names_the_proof(
    monkeypatch, tmp_path, approve_candidate_lists
):
    candidate = ProofCandidate(
        theorem_id="verified-candidate",
        statement="True",
        formal_sketch="Trivial verified theorem.",
    )
    lean_code = "import Mathlib\n\ntheorem verified_candidate : True := by trivial\n"
    feedback = ProofAttemptFeedback(
        attempt=1, theorem_id=candidate.theorem_id, lean_code=lean_code, success=True
    )
    observation = RealWorkflowObservation(runtime_root=tmp_path, mode=WorkflowMode.MANUAL_COMPILER)
    events: list[tuple[str, dict]] = []
    registered: set[str] = set()
    registered_at_emit: list[bool] = []
    registration_attempts: list[object] = []
    second_attempt_started = asyncio.Event()
    release_registration = asyncio.Event()

    async def resolved(**_kwargs):
        return [candidate]

    async def lean_accepts(**kwargs):
        return _LeanVerificationOutcome(
            candidate=candidate,
            proof_label=kwargs["proof_label"],
            success=True,
            theorem_name="verified_candidate",
            lean_code=lean_code,
            attempts=[feedback],
        )

    async def integrity_passes(**_kwargs):
        return LeanProofIntegrityResult(
            valid=True,
            actual_theorem_statement="True",
            actual_theorem_name="verified_candidate",
        )

    stored = SimpleNamespace(
        proof_id="proof-registered",
        novel=False,
        novelty_tier="not_novel",
        novelty_reasoning="Conservative classification.",
    )

    async def register(**kwargs):
        registration_attempts.append(kwargs.get("novelty_classification"))
        if len(registration_attempts) == 1:
            # The first registration fails after Lean accepted the proof.
            raise stage_module.RetryableProviderError(
                provider="openrouter",
                provider_label="OpenRouter",
                role_id="autonomous_proof_novelty",
                model="validator",
                reason="transient_provider_error",
                message="upstream timeout",
            )
        second_attempt_started.set()
        await release_registration.wait()
        registered.add(stored.proof_id)
        observation.manual_proofs_active.add(stored.proof_id)
        return SimpleNamespace(record=stored, duplicate=False)

    async def broadcast(event_type, payload):
        events.append((event_type, payload))
        if event_type == "proof_verified":
            registered_at_emit.append(payload.get("proof_id") in registered)
            observation.emit(event_type, **payload)
            # Checked at the moment of emission, against what is registered right now.
            assert_invariant(observation, "events.proof_verified_after_registration")

    monkeypatch.setattr(stage_module.system_config, "lean4_enabled", True)
    stage = ProofVerificationStage()
    monkeypatch.setattr(stage, "_resolve_candidates", resolved)
    monkeypatch.setattr(stage, "_run_lean_pipeline_for_candidate", lean_accepts)
    monkeypatch.setattr(stage_module, "validate_full_lean_proof_integrity", integrity_passes)
    monkeypatch.setattr(stage_module, "register_verified_lean_proof", register)
    monkeypatch.setattr(
        stage._dependency_extractor, "extract_dependencies", AsyncMock(return_value=[])
    )

    run = asyncio.create_task(
        stage.run(
            content="Source",
            source_type="brainstorm",
            source_id="topic-1",
            user_prompt="Prove True",
            submitter_model="model",
            submitter_context=20_000,
            submitter_max_tokens=2_000,
            validator_model="validator",
            validator_context=20_000,
            validator_max_tokens=2_000,
            broadcast_fn=broadcast,
            novel_proofs_db=AsyncMock(),
            theorem_candidates=[candidate],
            trigger="manual",
            append_to_source=False,
        )
    )
    await asyncio.wait_for(second_attempt_started.wait(), timeout=10)
    # Lean has accepted the proof and one registration already failed, yet nothing
    # is announced while registration is still in flight.
    assert not [name for name, _payload in events if name == "proof_verified"]

    release_registration.set()
    result = await asyncio.wait_for(run, timeout=10)

    verified = [payload for name, payload in events if name == "proof_verified"]
    assert len(verified) == 1
    assert verified[0]["proof_id"] == "proof-registered"
    assert registered_at_emit == [True]
    assert len(registration_attempts) == 2
    assert result.verified_count == 1


USER_PROMPT = (
    "Design a corrosion-resistant coupling for a tidal turbine shaft and justify each "
    "material choice against the stated salinity and torque limits."
)


def _completion(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def _submitter(monkeypatch, user_prompt: str, shared_training: str):
    """A real SubmitterAgent on the real ContextAllocator; only RAG and the model are fake."""
    index = SourceTaggedRagIndex()
    index.add("rag_shared_training.txt", "RETRIEVED SHARED EVIDENCE")
    monkeypatch.setattr("backend.aggregator.core.context_allocator.rag_manager", index)
    monkeypatch.setattr(
        ContextAllocator, "_get_shared_training_rag_sources", lambda _self: ["rag_shared_training.txt"]
    )
    monkeypatch.setattr(
        "backend.aggregator.core.context_allocator.count_tokens", lambda text: len(text.split())
    )
    agent = SubmitterAgent(
        submitter_id=1,
        model_name="model-a",
        user_prompt=user_prompt,
        user_files_content={},
        context_window=12_000,
        max_output_tokens=512,
    )
    model_call = AsyncMock(
        return_value=_completion(
            '{"submission_type":"idea","submission":"Use a duplex steel sleeve.",'
            '"reasoning":"It resists chloride pitting at the stated torque."}'
        )
    )
    monkeypatch.setattr(
        submitter_module.shared_training_memory, "get_all_content", AsyncMock(return_value=shared_training)
    )
    monkeypatch.setattr(agent.local_memory, "get_all_content", AsyncMock(return_value=""))
    monkeypatch.setattr(agent.local_memory, "get_rejection_entries", AsyncMock(return_value=()))
    monkeypatch.setattr(agent.local_memory, "add_rejection", AsyncMock())
    manager = submitter_module.api_client_manager
    monkeypatch.setattr(manager, "prewarm_assistant_memory_context", AsyncMock())
    monkeypatch.setattr(manager, "generate_completion", model_call)
    monkeypatch.setattr(manager, "extract_call_metadata", lambda response: {})
    monkeypatch.setattr(submitter_module.lm_studio_client, "cache_model_load_config", AsyncMock())
    return agent, model_call, index


@pytest.mark.asserts_law("prompt.user_prompt_direct_injected", checker=True)
@pytest.mark.asyncio
async def test_user_prompt_is_direct_injected_whole_even_when_other_context_is_offloaded(
    monkeypatch, tmp_path
):
    # The accepted-submission database is far too large to fit, so it goes to RAG.
    agent, model_call, index = _submitter(monkeypatch, USER_PROMPT, "shared " * 100_000)

    submission = await agent._generate_submission()

    assert submission is not None
    prompt = model_call.await_args.kwargs["messages"][0]["content"]
    assert index.calls, "the oversized database was not offloaded to retrieval"
    assert "RETRIEVED SHARED EVIDENCE" in prompt
    # The whole prompt is present verbatim and ahead of the retrieved evidence.
    assert USER_PROMPT in prompt
    assert prompt.index(USER_PROMPT) < prompt.index("RETRIEVED SHARED EVIDENCE")
    # It is not sourced from retrieval: no indexed document contains it.
    assert all(USER_PROMPT not in document.text for document in index.documents)

    # A prompt too large to inject directly stops the call; it is never cut or offloaded.
    oversized_prompt = "goal " * 50_000
    oversized_agent, oversized_model_call, oversized_index = _submitter(
        monkeypatch, oversized_prompt, ""
    )
    with pytest.raises(ContextAllocationError):
        await oversized_agent._generate_submission()
    oversized_model_call.assert_not_awaited()
    assert not oversized_index.calls

    observation = RealWorkflowObservation(runtime_root=tmp_path, mode=WorkflowMode.MANUAL_AGGREGATOR)
    observation.prompt_user_direct_injected = (
        USER_PROMPT in prompt and oversized_model_call.await_count == 0
    )
    assert_invariant(observation, "prompt.user_prompt_direct_injected")


def _overflow(theorem_id: str) -> ProofAttemptFeedback:
    return ProofAttemptFeedback(
        attempt=1,
        theorem_id=theorem_id,
        error_output="MANDATORY FULL SOURCE CONTEXT OVERFLOW",
        overflow_origin="local_preflight",
        prompt_tokens=11_000,
        max_input_tokens=10_000,
    )


def _failed(kwargs, attempts) -> _LeanVerificationOutcome:
    overflowed = stage_module.ProofFormalizationAgent.is_context_overflow_feedback(attempts[-1])
    return _LeanVerificationOutcome(
        candidate=kwargs["theorem_candidate"],
        proof_label=kwargs["proof_label"],
        success=False,
        theorem_name="",
        lean_code="",
        attempts=list(attempts),
        context_overflow_payload=(
            {"role_id": "autonomous_proof_formalization_manual_paper", "configured_model": "fake-model"}
            if overflowed
            else {}
        ),
    )


@pytest.mark.asserts_law("events.continuous_manual_overflow_terminal_after_drain")
@pytest.mark.asyncio
async def test_continuous_manual_run_ends_on_overflow_only_after_every_candidate_settled(
    monkeypatch, tmp_path, approve_candidate_lists
):
    manager, events, sleep_acquires, sleep_releases = await _proof_loop_environment(
        monkeypatch, tmp_path
    )
    order: list[str] = []
    rounds: list[int] = []
    cancelled: list[str] = []
    first_returned = {1: asyncio.Event(), 2: asyncio.Event()}
    candidates = {
        1: [ProofCandidate(theorem_id="overflow-1", statement="True"),
            ProofCandidate(theorem_id="attempted-1", statement="False")],
        2: [ProofCandidate(theorem_id="overflow-2", statement="True"),
            ProofCandidate(theorem_id="late-overflow-2", statement="False")],
    }
    stage = ProofVerificationStage()

    async def resolved(**_kwargs):
        return list(candidates[rounds[-1]])

    async def pipeline(**kwargs):
        theorem_id = kwargs["theorem_candidate"].theorem_id
        round_index = rounds[-1]
        try:
            if theorem_id.startswith("overflow-"):
                first_returned[round_index].set()
                order.append(f"{theorem_id} overflowed")
                return _failed(kwargs, [_overflow(theorem_id)])
            # The sibling is still running when the first candidate overflows.
            await first_returned[round_index].wait()
            for _ in range(5):
                await asyncio.sleep(0)
            if theorem_id == "attempted-1":
                order.append(f"{theorem_id} reached the model")
                return _failed(
                    kwargs,
                    [ProofAttemptFeedback(
                        attempt=1,
                        theorem_id=theorem_id,
                        lean_code="theorem t : False := by simp",
                        error_output="t.lean:1:0: error: simp made no progress",
                    )],
                )
            order.append(f"{theorem_id} overflowed")
            return _failed(kwargs, [_overflow(theorem_id)])
        except asyncio.CancelledError:
            cancelled.append(theorem_id)
            raise

    async def run_manual(**kwargs):
        rounds.append(kwargs["proof_round_index"])
        return await stage.run_manual(**kwargs)

    async def broadcast(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))
        if event_type == "context_overflow_error":
            order.append("context_overflow_error")

    monkeypatch.setattr(stage, "_resolve_candidates", resolved)
    monkeypatch.setattr(stage, "_run_lean_pipeline_for_candidate", pipeline)
    monkeypatch.setattr(proofs_route.websocket, "broadcast_event", broadcast)
    monkeypatch.setattr(
        proofs_route,
        "autonomous_coordinator",
        SimpleNamespace(_proof_verification_stage=SimpleNamespace(run_manual=run_manual)),
    )

    queued = await proofs_route.run_manual_proof_check(
        ProofCheckRequest(source_type="paper", source_id="paper-loop", run_mode="loop_with_pruning")
    )
    control = manager._runs[queued.proof_run_id]
    await asyncio.wait_for(control.task, timeout=20)

    # Round 1: one candidate overflowed, its sibling reached the model, so the run went on.
    # Round 2: nothing could reach the model, and the run ended only after the late
    # candidate had settled too.
    assert rounds == [1, 2]
    assert cancelled == []
    assert order == [
        "overflow-1 overflowed",
        "attempted-1 reached the model",
        "overflow-2 overflowed",
        "late-overflow-2 overflowed",
        "context_overflow_error",
    ]
    terminal = [payload for name, payload in events if name == "context_overflow_error"]
    assert len(terminal) == 1
    assert terminal[0]["fatal"] is True
    assert terminal[0]["scope"] == "manual"
    assert terminal[0]["run_mode"] == "loop_with_pruning"
    assert terminal[0]["proof_round_index"] == 2
    assert sorted(terminal[0]["deferred_candidate_ids"]) == ["late-overflow-2", "overflow-2"]
    nonfatal = [payload for name, payload in events if name == "proof_context_overflow"]
    assert all(payload["fatal"] is False for payload in nonfatal)
    assert control.snapshot.status == "error"
    assert control.snapshot.terminal_reason == "context_overflow"
    assert control.snapshot.cleanup_completed
    assert len(sleep_acquires) == len(sleep_releases) == 1


class _RecordingConnection:
    """Stands in for one browser tab on the real WebSocket manager."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))


@pytest.mark.asyncio
async def test_proof_events_reach_the_websocket_with_owning_scope_and_phase(
    monkeypatch, tmp_path, approve_candidate_lists
):
    """Proof-run, proof-stage and pruning events name their owner and phase.

    This is not claimed as evidence for ``events.frontend_events_include_scope_phase``:
    that law also covers Assistant events, and ``assistant_proof_pack_stopped`` is
    broadcast with a workflow only (see the blocked coverage record).
    """
    manager, _events, _acquires, _releases = await _proof_loop_environment(monkeypatch, tmp_path)
    connection = _RecordingConnection()
    monkeypatch.setattr(websocket_route.manager, "active_connections", [connection])
    # Everything below is sent through the manager's real normalising broadcast.
    monkeypatch.setattr(proofs_route.websocket, "broadcast_event", websocket_route.manager.broadcast)
    stage = ProofVerificationStage()
    candidate = ProofCandidate(theorem_id="attempted", statement="True")

    async def resolved(**_kwargs):
        return [candidate]

    async def pipeline(**kwargs):
        return _failed(
            kwargs,
            [ProofAttemptFeedback(
                attempt=1,
                theorem_id=candidate.theorem_id,
                lean_code="theorem t : True := by simp",
                error_output="t.lean:1:0: error: simp made no progress",
            )],
        )

    monkeypatch.setattr(stage, "_resolve_candidates", resolved)
    monkeypatch.setattr(stage, "_run_lean_pipeline_for_candidate", pipeline)
    monkeypatch.setattr(
        proofs_route,
        "autonomous_coordinator",
        SimpleNamespace(_proof_verification_stage=SimpleNamespace(run_manual=stage.run_manual)),
    )
    queued = await proofs_route.run_manual_proof_check(
        ProofCheckRequest(source_type="paper", source_id="paper-loop", run_mode="one_round")
    )
    await asyncio.wait_for(manager._runs[queued.proof_run_id].task, timeout=20)

    env = await pruning_laws._environment(monkeypatch, tmp_path / "pruning")
    coordinator = env.coordinator(broadcast_fn=websocket_route.manager.broadcast)
    env.model.proposer.append(await env.proposal("proof-weak", "proof-strong"))
    env.model.validator.append(env.verdict("accept", "proof-weak", "proof-strong"))
    try:
        await env.review(coordinator)
    finally:
        await coordinator.drain(preserve_pending=False)

    proof_events = [m for m in connection.messages if m["type"].startswith("proof_")]
    seen = {message["type"] for message in proof_events}
    assert {
        "proof_run_queued",
        "proof_run_round_started",
        "proof_check_started",
        "proof_check_complete",
        "proof_run_round_complete",
        "proof_prune_review_started",
        "proof_prune_applied",
    } <= seen
    for message in proof_events:
        data = message["data"]
        missing = [
            key
            for key in (
                "activity_workflow",
                "activity_run_id",
                "activity_generation",
                "activity_source_type",
                "activity_source_id",
                "activity_phase",
            )
            if not data.get(key)
        ]
        assert not missing, f"{message['type']} lacks {missing}"
        assert data["scope"] == "manual", message["type"]
    run_events = [m["data"] for m in proof_events if m["type"].startswith("proof_run_")]
    assert {data["activity_run_id"] for data in run_events} == {queued.proof_run_id}
