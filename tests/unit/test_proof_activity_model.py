"""Every proof Live Activity event names the proof model that did the work."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.autonomous.core.proof_verification_stage import ProofVerificationStage
from backend.compiler.agents.high_param_submitter import HighParamSubmitter
from backend.leanoj.core.leanoj_coordinator import LeanOJCoordinator
from backend.shared.config import system_config


@pytest.mark.asyncio
async def test_proof_stage_events_name_the_proof_and_validator_models():
    events = []

    async def broadcast(event, data):
        events.append((event, data))

    with patch.object(system_config, "lean4_enabled", False):
        await ProofVerificationStage().run(
            content="Source", source_type="brainstorm", source_id="topic_model_label",
            user_prompt="Prove True", submitter_model="vendor/proof-model",
            submitter_context=8000, submitter_max_tokens=1000,
            validator_model="vendor/validator-model", validator_context=8000,
            validator_max_tokens=1000, broadcast_fn=broadcast, novel_proofs_db=object(),
        )

    assert {event for event, _ in events} >= {"proof_check_started", "proof_check_complete"}
    for event, data in events:
        assert data["proof_model"] == "vendor/proof-model", event
        assert data["validator_model"] == "vendor/validator-model", event


@pytest.mark.asyncio
async def test_proof_stage_broadcast_names_a_competing_model():
    events = []

    async def broadcast(event, data):
        events.append(data)

    stage = ProofVerificationStage()
    await stage._broadcast(broadcast, "proof_attempt_started", {"competitor_index": 1, "competitor_model": "second"})
    await stage._broadcast(broadcast, "proof_attempt_started", {"proof_model": "kept", "competitor_model": "second"})
    assert [data["proof_model"] for data in events] == ["second", "kept"]


@pytest.mark.asyncio
async def test_compiler_rigor_events_name_the_rigor_model():
    events = []

    async def broadcast(event, data):
        events.append(data)

    submitter = HighParamSubmitter.__new__(HighParamSubmitter)
    submitter.model_name = "vendor/rigor-model"
    submitter.websocket_broadcaster = broadcast
    await submitter._broadcast("proof_attempt_started", {"theorem_id": "t"})
    await submitter._broadcast("proof_attempt_started", {"competitor_model": "secondary"})
    assert [data["proof_model"] for data in events] == ["vendor/rigor-model", "secondary"]


def test_leanoj_proof_events_name_the_proof_model():
    coordinator = LeanOJCoordinator.__new__(LeanOJCoordinator)
    coordinator._request = SimpleNamespace(final_solver=SimpleNamespace(model_id="vendor/final-solver"))
    final = coordinator._with_proof_model("leanoj_final_attempt_failed", {"attempt": 1})
    edit = coordinator._with_proof_model("leanoj_master_proof_edit_applied", {})
    brainstorm = coordinator._with_proof_model(
        "leanoj_brainstorm_proof_verified", {"submitter_model": "vendor/brainstormer"})
    unrelated = coordinator._with_proof_model("leanoj_topic_accepted", {})
    assert final["proof_model"] == "vendor/final-solver"
    assert edit["proof_model"] == "vendor/final-solver"
    assert brainstorm["proof_model"] == "vendor/brainstormer"
    assert "proof_model" not in unrelated
