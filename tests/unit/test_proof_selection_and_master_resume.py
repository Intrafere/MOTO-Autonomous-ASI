"""A separate proof selection model, and checks continuing unfinished master proofs."""

import asyncio

import pytest

from backend.api.routes import proofs as proofs_route
from backend.autonomous.core.master_proof import (
    MasterProofState,
    MasterProofStore,
    master_proof_key,
)
from backend.autonomous.core.proof_verification_stage import _candidates_found_message
from backend.shared.api_client_manager import api_client_manager
from backend.shared.config import system_config
from backend.shared.models import (
    AutonomousResearchStartRequest,
    ProofCandidate,
    ProofCheckRequest,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
)


def _role(model_id: str, **overrides) -> ProofRoleConfigSnapshot:
    values = {
        "provider": "openrouter",
        "model_id": model_id,
        "context_window": 200_000,
        "max_output_tokens": 40_000,
    }
    values.update(overrides)
    return ProofRoleConfigSnapshot(**values)


def _snapshot(**fields) -> ProofRuntimeConfigSnapshot:
    return ProofRuntimeConfigSnapshot(
        brainstorm=_role("saved/proof-model"),
        paper=_role("saved/proof-model"),
        validator=_role("saved/validator"),
        assistant=_role("saved/assistant"),
        **fields,
    )


def _request(**fields) -> ProofCheckRequest:
    return ProofCheckRequest(source_type="brainstorm", source_id="topic_001", **fields)


def test_selection_override_replaces_only_the_selection_slot():
    snapshot = proofs_route._apply_proof_model_override(
        _snapshot(),
        _request(selection_model_override={
            "provider": "openrouter",
            "model_id": " picker/model ",
            "context_window": 500_000,
            "max_output_tokens": 100_000,
        }),
    )
    assert snapshot.selection.model_id == "picker/model"
    assert snapshot.selection.context_window == 500_000
    assert snapshot.brainstorm.model_id == snapshot.paper.model_id == "saved/proof-model"
    assert snapshot.validator.model_id == "saved/validator"


def test_unusable_selection_override_is_rejected():
    with pytest.raises(proofs_route.HTTPException) as caught:
        proofs_route._apply_proof_model_override(
            _snapshot(),
            _request(selection_model_override={"model_id": "", "context_window": 1, "max_output_tokens": 1}),
        )
    assert "select this proof run's proofs" in str(caught.value.detail)


def test_selection_model_chooses_and_proof_model_solves(monkeypatch):
    configured = {}
    monkeypatch.setattr(
        api_client_manager,
        "configure_role",
        lambda role_id, config: configured.__setitem__(role_id, config.model_id),
    )
    snapshot = _snapshot(selection=_role("picker/model"))
    proofs_route._configure_manual_roles("brainstorm", snapshot, proof_run_id="proof-run-x")
    suffix = proofs_route._manual_proof_role_suffix("brainstorm", "proof-run-x")
    assert configured[f"autonomous_proof_identification_{suffix}"] == "picker/model"
    assert configured[f"autonomous_proof_formalization_{suffix}"] == "saved/proof-model"
    assert configured[f"autonomous_proof_lemma_search_{suffix}"] == "saved/proof-model"


def test_without_a_selection_model_the_proof_model_chooses(monkeypatch):
    configured = {}
    monkeypatch.setattr(
        api_client_manager,
        "configure_role",
        lambda role_id, config: configured.__setitem__(role_id, config.model_id),
    )
    proofs_route._configure_manual_roles("brainstorm", _snapshot(), proof_run_id="proof-run-y")
    suffix = proofs_route._manual_proof_role_suffix("brainstorm", "proof-run-y")
    assert configured[f"autonomous_proof_identification_{suffix}"] == "saved/proof-model"


def test_autonomous_start_request_accepts_a_selection_model():
    request = AutonomousResearchStartRequest(
        user_research_prompt="goal",
        submitter_configs=[],
        validator_model="v",
        proof_selection={
            "provider": "openrouter",
            "model_id": "picker/model",
            "context_window": 500_000,
            "max_output_tokens": 100_000,
        },
    )
    assert request.proof_selection.model_id == "picker/model"
    assert AutonomousResearchStartRequest(
        user_research_prompt="goal", submitter_configs=[], validator_model="v"
    ).proof_selection is None


def _state(statement: str, *, run_id: str, source_id: str, status: str) -> MasterProofState:
    return MasterProofState(
        master_key=master_proof_key(
            run_id=run_id, source_type="brainstorm", source_id=source_id, statement=statement
        ),
        theorem_id="thm",
        statement=statement,
        status=status,
    )


def test_store_lists_only_this_sources_unfinished_master_proofs(tmp_path):
    store = MasterProofStore(tmp_path)

    async def scenario():
        for state in (
            _state("solving here", run_id="run-1", source_id="topic_001", status="solving"),
            _state("scaffolding here", run_id="run-1", source_id="topic_001", status="scaffolding"),
            _state("verified here", run_id="run-1", source_id="topic_001", status="verified"),
            _state("failed here", run_id="run-1", source_id="topic_001", status="failed"),
            _state("other source", run_id="run-1", source_id="topic_002", status="solving"),
            _state("other run", run_id="run-2", source_id="topic_001", status="solving"),
        ):
            await store.save(state)
        return await store.list_unfinished(
            run_id="run-1", source_type="brainstorm", source_id="topic_001"
        )

    statements = {state.statement for state in asyncio.run(scenario())}
    assert statements == {"solving here", "scaffolding here"}


class _ProofDatabase:
    def __init__(self, directory):
        self.directory = directory

    def get_master_proofs_dir(self):
        return self.directory


def _owned(statement, owner, *, status="solving"):
    state = _state(statement, run_id="run-1", source_id="topic_001", status=status)
    state.owner_run_id = owner
    return state


def _old_round(tmp_path, *, owner="new-run", replayed=False, busy=()):
    return asyncio.run(proofs_route._old_round_master_proofs(
        _ProofDatabase(tmp_path),
        run_id="run-1",
        source_type="brainstorm",
        source_id="topic_001",
        owner=owner,
        replayed=replayed,
        busy_owners=set(busy),
    ))


def _save_in_order(tmp_path, states):
    import os
    import time

    store = MasterProofStore(tmp_path)
    for offset, state in enumerate(states):
        asyncio.run(store.save(state))
        path = tmp_path / f"master_proof_{state.master_key}.json"
        stamp = time.time() - 1000 + offset
        os.utime(path, (stamp, stamp))


def test_a_new_check_continues_only_the_most_recent_stopped_checks_master_proofs(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", True)
    _save_in_order(tmp_path, [
        _owned("older stopped", "run-a"),
        _owned("unowned legacy", ""),
        _owned("newest stopped one", "run-b"),
        _owned("newest stopped two", "run-b", status="scaffolding"),
        _owned("still running", "run-busy"),
    ])
    states = _old_round(tmp_path, busy=["run-busy"])
    assert [state.statement for state in states] == ["newest stopped one", "newest stopped two"]

    candidates = proofs_route._master_proof_candidates(states)
    assert {candidate.proposal_kind for candidate in candidates} == {"master_proof"}
    # The candidate's statement gives the same key, so the saved scaffold is loaded.
    assert master_proof_key(
        run_id="run-1", source_type="brainstorm", source_id="topic_001",
        statement=candidates[0].statement,
    ) == states[0].master_key


def test_a_check_queued_by_save_and_restart_continues_only_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", True)
    _save_in_order(tmp_path, [_owned("mine", "run-a"), _owned("newer other", "run-b")])
    assert [state.statement for state in _old_round(tmp_path, owner="run-a", replayed=True)] == ["mine"]
    assert _old_round(tmp_path, owner="run-c", replayed=True) == []


def test_nothing_is_continued_when_no_stopped_check_owns_master_proofs(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", True)
    _save_in_order(tmp_path, [_owned("legacy", ""), _owned("running", "run-busy")])
    assert _old_round(tmp_path, busy=["run-busy"]) == []


def test_restart_proof_loop_closes_only_the_old_rounds_master_proofs(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", True)
    _save_in_order(tmp_path, [_owned("other", "run-a"), _owned("old round", "run-b")])
    closed = asyncio.run(proofs_route._close_master_proofs(_ProofDatabase(tmp_path), _old_round(tmp_path)))
    assert closed == 1
    remaining = asyncio.run(MasterProofStore(tmp_path).list_unfinished(
        run_id="run-1", source_type="brainstorm", source_id="topic_001",
    ))
    assert [state.statement for state in remaining] == ["other"]


def test_no_master_proofs_are_resumed_while_master_proofs_are_off(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", False)
    monkeypatch.setattr(system_config, "proof_single_shot_enabled", True)
    _save_in_order(tmp_path, [_owned("open master", "run-a")])
    assert _old_round(tmp_path) == []


def test_candidates_found_message_names_resumed_master_proofs():
    assert _candidates_found_message(approved=2, proposed=3, resumed=0) == (
        "Validator approved 2 of 3 proposed candidates for Lean."
    )
    assert _candidates_found_message(approved=0, proposed=0, resumed=2) == (
        "Continuing 2 unfinished master proofs of the stopped check from their saved steps; "
        "this round proposes no new proofs."
    )


def test_a_check_stamps_itself_as_owner_of_the_master_proofs_it_works_on(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from backend.autonomous.core.master_proof import master_proof_owner
    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    saved = _owned("saved master", "run-old")
    saved.scaffold_code = "theorem saved : True := by sorry\n"
    asyncio.run(MasterProofStore(tmp_path).save(saved))
    monkeypatch.setattr(
        ProofVerificationStage, "_solve_master_proof", AsyncMock(return_value="solved"),
    )

    async def scenario():
        master_proof_owner.set("run-new")
        return await ProofVerificationStage()._run_master_proof(
            candidate=ProofCandidate(
                theorem_id="resumed_master_x", statement="saved master", proposal_kind="master_proof",
            ),
            base_event={},
            proof_label="A",
            user_prompt="goal",
            source_type="brainstorm",
            source_id="topic_001",
            source_content="",
            source_title="",
            submitter_model="m",
            submitter_context=100_000,
            submitter_max_tokens=10_000,
            validator_model="v",
            validator_context=100_000,
            validator_max_tokens=10_000,
            role_suffix="x",
            novel_proofs_db=_ProofDatabase(tmp_path),
            run_id="run-1",
            broadcast_fn=AsyncMock(),
            should_stop=lambda: False,
            restart_if_failed=False,
        )

    assert asyncio.run(scenario()) == "solved"
    reloaded = asyncio.run(MasterProofStore(tmp_path).load(saved.master_key))
    assert reloaded.owner_run_id == "run-new"
