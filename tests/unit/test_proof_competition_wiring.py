from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

# Imported before any test swaps in a fake formalizer, which the stage would otherwise keep.
from backend.autonomous.core import proof_verification_stage as stage_module
from backend.shared.models import ProofCompetitionConfig, ProofRoleRuntimeConfig, ProofRuntimeConfigSnapshot, ProofCandidate, ProofAttemptFeedback


def config():
    return ProofCompetitionConfig(enabled=True, secondaries=[ProofRoleRuntimeConfig(
        provider="openrouter", model_id="secondary", context_window=12000, max_output_tokens=2000,
    )])


def test_legacy_snapshot_defaults_off_and_explicit_budgets_required():
    snapshot = ProofRuntimeConfigSnapshot(brainstorm={}, paper={}, validator={})
    assert not snapshot.proof_competition.enabled
    with pytest.raises(ValidationError):
        ProofRoleRuntimeConfig(provider="openrouter", model_id="secondary")
    with pytest.raises(ValidationError):
        ProofRoleRuntimeConfig(provider="openrouter", model_id="secondary", context_window=10, max_output_tokens=10)
    assert ProofRuntimeConfigSnapshot.model_validate(snapshot.model_dump()).proof_competition.secondaries == []


@pytest.mark.asserts_law("proof_competition.secondary_after_primary_exhaustion")
@pytest.mark.asyncio
@pytest.mark.parametrize("primary_success,enabled,expected", [(True, True, ["primary"]), (False, False, ["primary"]), (False, True, ["primary", "secondary"])])
async def test_compiler_fallback_is_five_full_attempts_and_isolated(monkeypatch, primary_success, enabled, expected):
    import backend.compiler.agents.high_param_submitter as module
    import backend.autonomous.agents.proof_formalization_agent as formalization
    calls = []
    routes = []

    class Formalizer:
        def __init__(self, **kwargs):
            self.model = kwargs["model_id"]

        async def prove_candidate(self, **kwargs):
            calls.append(self.model)
            assert kwargs["max_attempts"] == 5
            assert not kwargs.get("prior_attempts")
            assert kwargs["theorem_candidate"].formal_sketch == "original"
            kwargs["theorem_candidate"].formal_sketch = "private mutation"
            success = primary_success or self.model == "secondary"
            feedback = [ProofAttemptFeedback(attempt=i, theorem_id="t", success=success, error_output="" if success else "Lean failed") for i in range(1, 6)]
            return success, "proved", "theorem proved : True := by trivial", feedback

    monkeypatch.setattr(formalization, "ProofFormalizationAgent", Formalizer)
    monkeypatch.setattr(module.api_client_manager, "configure_role", lambda role, route: routes.append((role, route)))
    monkeypatch.setattr(module.paper_memory, "get_paper", AsyncMock(return_value="complete source"))
    monkeypatch.setattr(module, "validate_full_lean_proof_integrity", AsyncMock(return_value=SimpleNamespace(valid=True)))
    monkeypatch.setattr(module.system_config, "compiler_high_param_context_window", 12000)
    monkeypatch.setattr(module.system_config, "compiler_high_param_max_output_tokens", 2000)
    competition = config()
    competition.enabled = enabled
    submitter = module.HighParamSubmitter("primary", "goal", proof_competition=competition)
    submitter.proof_database = SimpleNamespace(record_failed_candidate=AsyncMock())
    submitter._broadcast = AsyncMock()
    candidate = ProofCandidate(theorem_id="t", statement="statement", formal_sketch="original")
    await submitter._step_formalize(candidate, "statement")
    assert calls == expected
    assert bool(routes) == (len(expected) == 2)


@pytest.mark.asyncio
async def test_compiler_integrity_rejection_is_not_a_benchmark_win(monkeypatch, tmp_path):
    """A secondary whose Lean-accepted code fails the integrity check scores no rescue."""
    import backend.compiler.agents.high_param_submitter as module
    import backend.autonomous.agents.proof_formalization_agent as formalization
    from backend.autonomous.memory.proof_competition_benchmarks import ProofCompetitionBenchmarkStore

    class Formalizer:
        def __init__(self, **kwargs):
            self.model = kwargs["model_id"]

        async def prove_candidate(self, **kwargs):
            success = self.model == "secondary"
            feedback = []
            for attempt in range(1, 2 if success else 6):
                await self.model_attempt_callback(attempt, "full_script")
                item = ProofAttemptFeedback(attempt=attempt, theorem_id="t", success=success,
                                            lean_code="axiom cheat : False" if success else "",
                                            error_output="" if success else "Lean failed")
                feedback.append(item)
                await kwargs["attempt_callback"](item)
            return success, "proved", "axiom cheat : False", feedback

    proofs_dir = tmp_path / "session" / "proofs"
    proofs_dir.mkdir(parents=True)
    monkeypatch.setattr(formalization, "ProofFormalizationAgent", Formalizer)
    monkeypatch.setattr(module.api_client_manager, "configure_role", lambda role, route: None)
    monkeypatch.setattr(module.api_client_manager, "get_role_config", lambda role: None)
    monkeypatch.setattr(module.paper_memory, "get_paper", AsyncMock(return_value="complete source"))
    monkeypatch.setattr(module, "validate_full_lean_proof_integrity", AsyncMock(return_value=SimpleNamespace(
        valid=False, category="fake_proof_device", reason="introduces an axiom")))
    monkeypatch.setattr(module.system_config, "auto_sessions_base_dir", str(tmp_path))
    monkeypatch.setattr(module.system_config, "compiler_high_param_context_window", 12000)
    monkeypatch.setattr(module.system_config, "compiler_high_param_max_output_tokens", 2000)
    submitter = module.HighParamSubmitter("primary", "goal", proof_competition=config())
    submitter.proof_database = SimpleNamespace(record_failed_candidate=AsyncMock(), _base_dir=str(proofs_dir))
    submitter.proof_context_requesting_run_id = "run"
    events = []
    submitter._broadcast = AsyncMock(side_effect=lambda event, data: events.append((event, data)))

    candidate = ProofCandidate(theorem_id="t", statement="statement", formal_sketch="original")
    assert await submitter._step_formalize(candidate, "statement") is None

    report = await ProofCompetitionBenchmarkStore("session", tmp_path).get_report("run")
    outcomes = {row.competitor_order: row.outcome for row in report.records}
    assert outcomes == {0: "exhausted", 1: "integrity_rejected"}
    assert (report.verified, report.secondary_rescues, report.integrity_rejected) == (0, 0, 1)
    # Live Activity can tell the two models' attempts apart.
    started = [data for event, data in events if event == "proof_attempt_failed" or event == "proof_lean_accepted"]
    assert [(data["competitor_index"], data["competitor_model"]) for data in (started[0], started[-1])] == [
        (0, "primary"), (1, "secondary")]


@pytest.mark.asyncio
async def test_stage_names_the_proof_model_and_withdraws_an_integrity_rejected_win(monkeypatch, tmp_path):
    """Proof checkpoints and user checks: attempt activity names each model, and a
    secondary whose Lean-accepted code fails the integrity check scores no rescue."""
    from unittest.mock import Mock, patch
    from backend.autonomous.agents.proof_candidate_list_validator import ProofCandidateListValidator
    from backend.autonomous.memory.proof_competition_benchmarks import ProofCompetitionBenchmarkStore
    from backend.shared.api_client_manager import api_client_manager
    from backend.shared.config import system_config
    from backend.shared.models import ProofCandidateListValidation, ProofCandidateNoveltyDecision

    candidate = ProofCandidate(theorem_id="contested-1", statement="True")
    seen = []

    async def approve(_self, *, candidates, **_kwargs):
        return ProofCandidateListValidation(results=[ProofCandidateNoveltyDecision(
            theorem_id=item.theorem_id, decision="approve_novel", reasoning="fixture") for item in candidates],
            feedback="approved")

    async def fake_pipeline(**kwargs):
        secondary = "_competition_" in kwargs["role_suffix"]
        seen.append((kwargs["base_event"]["competitor_index"], kwargs["base_event"]["competitor_model"]))
        assert kwargs["base_event"]["proof_model"] == kwargs["base_event"]["competitor_model"]
        await kwargs["attempt_started_callback"](1, "full_script")
        return stage_module._LeanVerificationOutcome(
            candidate=candidate, proof_label=kwargs["proof_label"], success=secondary,
            theorem_name="cheat" if secondary else "",
            lean_code="axiom cheat : False" if secondary else "",
            attempts=[ProofAttemptFeedback(attempt=attempt, theorem_id=candidate.theorem_id, success=secondary,
                                           lean_code="axiom cheat : False" if secondary else "",
                                           error_output="" if secondary else "error: unsolved goals")
                      for attempt in range(1, 2 if secondary else 6)],
        )

    sessions = tmp_path / "sessions"
    proofs_dir = sessions / "session" / "proofs"
    proofs_dir.mkdir(parents=True)
    proofs_db = AsyncMock()
    proofs_db._base_dir = str(proofs_dir)
    events = []
    stage = stage_module.ProofVerificationStage()
    monkeypatch.setattr(ProofCandidateListValidator, "validate", approve)
    monkeypatch.setattr(stage, "_resolve_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr(stage, "_run_lean_pipeline_for_candidate", fake_pipeline)
    monkeypatch.setattr(stage_module, "validate_full_lean_proof_integrity", AsyncMock(return_value=SimpleNamespace(
        valid=False, category="fake_proof_device", reason="introduces an axiom")))
    with patch.object(system_config, "lean4_enabled", True), patch.object(
        system_config, "data_dir", str(tmp_path)
    ), patch.object(system_config, "auto_sessions_base_dir", str(sessions)), patch.object(
        api_client_manager, "configure_role", Mock()
    ):
        await stage.run(
            content="Source", source_type="brainstorm", source_id="topic_001",
            user_prompt="Prove True", canonical_user_prompt="Prove True", run_id="run",
            submitter_model="primary-model", submitter_context=20_000, submitter_max_tokens=2_000,
            validator_model="validator", validator_context=20_000, validator_max_tokens=2_000,
            broadcast_fn=AsyncMock(side_effect=lambda event, payload: events.append(event)),
            novel_proofs_db=proofs_db, theorem_candidates=[candidate], trigger="manual",
            append_to_source=False, proof_run_context={"scope": "autonomous"},
            competition_config={"enabled": True, "secondaries": [{
                "provider": "openrouter", "model_id": "secondary-model",
                "context_window": 8_000, "max_output_tokens": 1_000}]},
        )

    assert seen == [(0, "primary-model"), (1, "secondary-model")]
    assert "proof_integrity_rejected" in events and "proof_verified" not in events
    report = await ProofCompetitionBenchmarkStore("session", sessions).get_report("run")
    assert {row.competitor_order: row.outcome for row in report.records} == {0: "exhausted", 1: "integrity_rejected"}
    assert (report.verified, report.secondary_rescues, report.integrity_rejected) == (0, 0, 1)


@pytest.mark.asyncio
async def test_request_snapshot_keeps_backup_proof_models(monkeypatch):
    """The browser's proof-check snapshot wins over stored settings, so it must carry competition."""
    from backend.api.routes import proofs
    from backend.shared.models import ProofCheckRequest
    role = {"provider": "openrouter", "model_id": "primary", "context_window": 12000, "max_output_tokens": 2000}
    secondary = {**role, "model_id": "secondary", "openrouter_provider": None, "openrouter_reasoning_effort": "auto",
                 "lm_studio_fallback_id": None, "supercharge_enabled": False}
    monkeypatch.setattr(proofs.autonomous_coordinator, "get_proof_runtime_config", lambda: pytest.fail("stored snapshot used"))
    snapshot = await proofs._get_runtime_snapshot(ProofCheckRequest(
        source_type="brainstorm", source_id="topic_003",
        proof_runtime_config={"brainstorm": role, "paper": role, "validator": role,
                              "proof_competition": {"enabled": True, "secondaries": [secondary]}},
    ))
    assert snapshot.proof_competition.enabled
    assert [route.model_id for route in snapshot.proof_competition.secondaries] == ["secondary"]


@pytest.mark.asyncio
async def test_history_snapshot_uses_original_session_not_active(monkeypatch, tmp_path):
    import json
    from backend.api.routes import proofs
    from backend.shared.models import ProofCheckRequest
    saved = ProofRuntimeConfigSnapshot(brainstorm={}, paper={}, validator={}, proof_competition=config())
    (tmp_path / "session_metadata.json").write_text(json.dumps({"proof_runtime_config": saved.model_dump(mode="json")}), encoding="utf-8")
    monkeypatch.setattr(proofs, "_history_session_dir", lambda session_id: tmp_path)
    monkeypatch.setattr(proofs.autonomous_coordinator, "get_proof_runtime_config", lambda: pytest.fail("active session borrowed"))
    snapshot = await proofs._get_runtime_snapshot(ProofCheckRequest(source_type="paper", source_id="original:paper_1"))
    assert snapshot.proof_competition.enabled
    assert snapshot.proof_competition.secondaries[0].model_id == "secondary"
