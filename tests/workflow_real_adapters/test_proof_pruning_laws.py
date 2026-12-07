"""Proof live-context pruning laws observed on the real coordinator and proof store.

Everything below runs the production ProofPruningCoordinator, the production
proposer/guard/Validator review service and a real ProofDatabase in a temporary
directory. Only the two model replies (proposer and Validator) are scripted.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from backend.autonomous.agents import proof_pruning_agent as pruning_agent_module
from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
from backend.autonomous.agents.proof_pruning_agent import ProofPruningReviewService
from backend.autonomous.core.proof_pruning_coordinator import ProofPruningCoordinator
from backend.autonomous.core.proof_verification_stage import ProofVerificationStage
from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared.models import (
    ProofAttemptFeedback,
    ProofCandidate,
    ProofPruneContextPressure,
    ProofRecord,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
)
from backend.shared.proof_search.assistant_coordinator import (
    _drop_current_run_supports_from_pack,
)
from backend.shared.proof_search.assistant_models import (
    AssistantProofPack,
    AssistantProofSupport,
)
from backend.shared.proof_search.indexer import ProofSearchIndexer
from backend.shared.proof_search.models import ProofSearchRequest
from backend.shared.proof_search.moto_sources import (
    _record_from_library_entry,
    normalize_proof_record,
)
from tests.workflow_harness.invariant_catalog import assert_invariant
from tests.workflow_harness.model import WorkflowMode
from tests.workflow_harness.real_adapters.observed_state import RealWorkflowObservation

OWNER_RUN = "owning-run"
FUTURE_RUN = "future-run"
CREATION_RUN = "creation-run"
STORE_ID = "manual:active"
AUTOMATIC_ACTOR = "automatic_proof_pruning"

# id -> (theorem name, statement). ``weak`` is the prune target, ``strong`` its
# retained support, ``route`` a distinct proof route, the rest keep the active set
# above the review minimum after one prune.
PROOFS = {
    "proof-weak": ("weakResult", "1 = 1"),
    "proof-strong": ("strongResult", "2 = 2"),
    "proof-route": ("otherRoute", "3 = 3"),
    "proof-extra-one": ("extraOne", "4 = 4"),
    "proof-extra-two": ("extraTwo", "5 = 5"),
}


def _record(
    proof_id: str,
    theorem_name: str,
    statement: str,
    *,
    run_id: str = CREATION_RUN,
    source_id: str = "paper-one",
) -> ProofRecord:
    return ProofRecord(
        proof_id=proof_id,
        theorem_statement=statement,
        theorem_name=theorem_name,
        source_type="paper",
        source_id=source_id,
        source_title="Pruning law paper",
        run_id=run_id,
        user_prompt="Prove the objective.",
        lean_code=f"theorem {theorem_name} : {statement} := by trivial",
        novel=True,
        novelty_tier="mathematical_discovery",
        independent_novelty_tier="mathematical_discovery",
        dependency_extraction_status="complete",
    )


def _runtime(context_window: int = 32_000) -> ProofRuntimeConfigSnapshot:
    role = ProofRoleConfigSnapshot(
        provider="lm_studio",
        model_id="scripted-model",
        context_window=context_window,
        max_output_tokens=1_000,
    )
    return ProofRuntimeConfigSnapshot(brainstorm=role, paper=role, validator=role, assistant=role)


def _reply(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


NO_PRUNE = json.dumps(
    {
        "action": "no_prune",
        "proof_id": None,
        "expected_theorem_hash": None,
        "expected_lean_hash": None,
        "reasoning": "Every active proof remains useful.",
    }
)


class HeldReply:
    """A model reply that waits until the test releases it."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self) -> str:
        self.started.set()
        await self.release.wait()
        return self.content


class ScriptedModel:
    """The only fake: queued proposer and Validator replies."""

    def __init__(self) -> None:
        self.proposer: list[Any] = []
        self.validator: list[Any] = []
        self.calls: list[str] = []
        self.accepts_served = 0

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        role = "proposer" if "prune_proposer" in kwargs["role_id"] else "validator"
        self.calls.append(role)
        queue = self.proposer if role == "proposer" else self.validator
        step = queue.pop(0) if queue else NO_PRUNE if role == "proposer" else None
        assert step is not None, "the Validator was called without a scripted reply"
        if callable(step):
            step = await step()
        if role == "validator" and '"decision": "accept"' in step:
            self.accepts_served += 1
        return _reply(step)


@dataclass
class PruningEnvironment:
    database: ProofDatabase
    model: ScriptedModel
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    pressure_sequence: int = 0

    def coordinator(self, **overrides: Any) -> ProofPruningCoordinator:
        async def broadcast(event: str, payload: dict[str, Any]) -> None:
            self.events.append((event, payload))

        settings: dict[str, Any] = {
            "proof_database": self.database,
            "runtime_snapshot": _runtime(),
            "proof_run_id": "proof-run-1",
            "run_mode": "loop_with_pruning",
            "run_id": OWNER_RUN,
            "lifecycle_generation": 1,
            "scope": "manual",
            "source_type": "paper",
            "source_id": "paper-one",
            "canonical_user_prompt": "Prove the objective.",
            "proof_store_id": STORE_ID,
            "broadcast_fn": broadcast,
        }
        settings.update(overrides)
        return ProofPruningCoordinator(**settings)

    def event_names(self) -> list[str]:
        return [name for name, _payload in self.events]

    async def proposal(self, target_id: str, support_id: str) -> str:
        target = await self.database.get_proof(target_id)
        assert target is not None
        return json.dumps(
            {
                "action": "propose_prune",
                "proof_id": target_id,
                "expected_theorem_hash": target.canonical_theorem_statement_hash,
                "expected_lean_hash": target.canonical_lean_code_hash,
                "prune_category": "superseded",
                "supporting_proof_ids": [support_id],
                "coverage_claims": [
                    {
                        "target_contribution": "The target result.",
                        "preserved_by_proof_ids": [support_id],
                        "explanation": "The retained proof preserves the contribution.",
                    }
                ],
                "reasoning": "The retained proof supersedes the target.",
            }
        )

    @staticmethod
    def verdict(decision: str, target_id: str, support_id: str) -> str:
        return json.dumps(
            {
                "decision": decision,
                "proof_id": target_id,
                "supporting_proof_ids": [support_id],
                "coverage_confirmed": decision == "accept",
                "reasoning": f"Validator decision: {decision}.",
            }
        )

    async def start_review(self, coordinator: ProofPruningCoordinator) -> asyncio.Task:
        """Queue one review through the real urgent context-pressure trigger."""
        self.pressure_sequence += 1
        await coordinator.on_context_pressure(
            ProofPruneContextPressure(
                trigger="context_pressure",
                active_proof_context_tokens=1_000 + self.pressure_sequence,
            ),
            urgent=True,
        )
        task = coordinator.active_task
        assert task is not None, "the pressure trigger did not schedule a review"
        return task

    async def review(self, coordinator: ProofPruningCoordinator) -> None:
        await asyncio.wait_for(await self.start_review(coordinator), timeout=10)

    async def user_set(self, proof_id: str, status: str) -> None:
        """Change one occurrence the way the user prune/restore control does."""
        record = await self.database.get_proof(proof_id)
        await self.database.set_live_context_status(
            proof_id=proof_id,
            status=status,
            expected_run_id=record.run_id,
            expected_proof_set_revision=await self.database.get_proof_set_revision(),
            actor="user",
            reason="",
            owning_run_id=OWNER_RUN,
            expected_theorem_hash=record.canonical_theorem_statement_hash,
            expected_lean_hash=record.canonical_lean_code_hash,
        )

    async def automatically_pruned(self) -> set[str]:
        return {
            record.proof_id
            for record in await self.database.get_all_proofs()
            if record.live_context_status == "pruned"
            and record.live_context_pruned_by == AUTOMATIC_ACTOR
        }

    async def context_ids(self, run_id: str) -> set[str]:
        return {
            record.proof_id
            for record in await self.database.get_all_proofs_for_live_context(run_id)
        }


async def _environment(monkeypatch, tmp_path: Path) -> PruningEnvironment:
    database = ProofDatabase()
    database.set_base_dir(tmp_path / "proofs")
    await database.initialize()
    for proof_id, (name, statement) in PROOFS.items():
        await database.add_proof_occurrence(_record(proof_id, name, statement))
    model = ScriptedModel()
    manager = pruning_agent_module.api_client_manager
    monkeypatch.setattr(manager, "generate_completion", model)
    monkeypatch.setattr(manager, "configure_role", lambda *_args, **_kwargs: None)
    return PruningEnvironment(database=database, model=model)


def _observation(tmp_path: Path) -> RealWorkflowObservation:
    return RealWorkflowObservation(runtime_root=tmp_path, mode=WorkflowMode.MANUAL_COMPILER)


@pytest.mark.asserts_law("proof_pruning.validator_gates_automatic_mutation", checker=True)
@pytest.mark.asyncio
async def test_automatic_prune_changes_context_only_after_validator_acceptance(
    monkeypatch, tmp_path
):
    env = await _environment(monkeypatch, tmp_path)
    coordinator = env.coordinator()
    revision = await env.database.get_proof_set_revision()
    proposal = await env.proposal("proof-weak", "proof-strong")
    try:
        # 1. A valid proposal the Validator rejects.
        env.model.proposer.append(proposal)
        env.model.validator.append(env.verdict("reject", "proof-weak", "proof-strong"))
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_rejected"

        # 2. A proposer reply that stays unusable after its one repair.
        env.model.proposer.extend(["not json", "still not json"])
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_error"

        # 3. A valid proposal whose Validator reply stays unusable.
        env.model.proposer.append(proposal)
        env.model.validator.extend(["not json", "still not json"])
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_error"

        # 4. A proposal with the wrong identity: the guard rejects before validation.
        validator_calls = env.model.calls.count("validator")
        env.model.proposer.append(proposal.replace(
            json.loads(proposal)["expected_lean_hash"], "not-the-lean-hash"
        ))
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_rejected"
        assert env.model.calls.count("validator") == validator_calls

        assert await env.automatically_pruned() == set()
        assert await env.database.get_proof_set_revision() == revision
        assert "proof_prune_applied" not in env.event_names()

        # 5. Only an accepted proposal mutates live context.
        env.model.proposer.append(proposal)
        env.model.validator.append(env.verdict("accept", "proof-weak", "proof-strong"))
        await env.review(coordinator)
    finally:
        await coordinator.drain(preserve_pending=False)

    assert env.event_names().count("proof_prune_applied") == 1
    assert await env.automatically_pruned() == {"proof-weak"}
    assert await env.database.get_proof_set_revision() > revision
    pruned = await env.database.get_proof("proof-weak")
    assert pruned.live_context_owner_run_id == OWNER_RUN
    assert pruned.live_context_prune_validator_reasoning == "Validator decision: accept."

    observation = _observation(tmp_path)
    observation.automatic_prune_proposals = env.event_names().count("proof_prune_proposed")
    observation.validator_prune_acceptances = env.model.accepts_served
    observation.automatic_prune_mutations = len(await env.automatically_pruned())
    assert observation.automatic_prune_proposals == 4
    assert observation.validator_prune_acceptances == 1
    assert_invariant(observation, "proof_pruning.validator_gates_automatic_mutation")


async def _prune_weak(env: PruningEnvironment) -> None:
    coordinator = env.coordinator()
    env.model.proposer.append(await env.proposal("proof-weak", "proof-strong"))
    env.model.validator.append(env.verdict("accept", "proof-weak", "proof-strong"))
    try:
        await env.review(coordinator)
    finally:
        await coordinator.drain(preserve_pending=False)
    assert await env.automatically_pruned() == {"proof-weak"}


def _search_ids(indexer: ProofSearchIndexer, run_id: str | None) -> set[str]:
    request = ProofSearchRequest(query="weakResult strongResult", corpora=["moto"], search_mode="text")
    if run_id is None:
        return {record.proof_id for record in indexer.search(request).results}
    return {
        record.proof_id
        for record in indexer.search(
            request, requesting_run_id=run_id, filter_live_context=True
        ).results
    }


@pytest.mark.asserts_law("proof_pruning.owning_run_context_excludes_pruned", checker=True)
@pytest.mark.asyncio
async def test_pruned_occurrence_leaves_owning_run_context_and_stays_for_future_runs(
    monkeypatch, tmp_path
):
    env = await _environment(monkeypatch, tmp_path)
    await _prune_weak(env)
    database = env.database

    # Canonical enumeration is never filtered.
    assert "proof-weak" in {record.proof_id for record in await database.get_all_proofs()}

    # Direct proof injection.
    owner_block = database.get_novel_proofs_for_injection(OWNER_RUN)
    future_block = database.get_novel_proofs_for_injection(FUTURE_RUN)
    assert "weakResult" not in owner_block and "strongResult" in owner_block
    assert "weakResult" in future_block
    assert "weakResult" not in database.inject_into_prompt("Goal.", OWNER_RUN)
    assert "weakResult" in database.inject_into_prompt("Goal.", FUTURE_RUN)

    # The model-context enumeration used by proof discovery and registration.
    owner_ids = await env.context_ids(OWNER_RUN)
    future_ids = await env.context_ids(FUTURE_RUN)
    assert "proof-weak" not in owner_ids and "proof-strong" in owner_ids
    assert "proof-weak" in future_ids

    # Unified proof search.
    indexer = ProofSearchIndexer(tmp_path / "proof-search.sqlite")
    indexer.rebuild([normalize_proof_record(record) for record in await database.get_all_proofs()])
    human_search = _search_ids(indexer, None)
    owner_search = _search_ids(indexer, OWNER_RUN)
    future_search = _search_ids(indexer, FUTURE_RUN)
    assert {"proof-weak", "proof-strong"} <= human_search
    assert "proof-weak" not in owner_search and "proof-strong" in owner_search
    assert "proof-weak" in future_search

    # A previously built Assistant pack is filtered again on every reuse. Assistant
    # never serves current-store records, so the occurrences are projected the way
    # the proof-history library exposes a stored session.
    pack = AssistantProofPack(
        workflow_mode="compiler",
        target_kind="proof_candidate",
        target_hash="reused-pack",
        results=[
            AssistantProofSupport.from_record(
                _record_from_library_entry(
                    {**record.model_dump(mode="json"), "session_id": "stored-session"},
                    default_corpus="moto",
                )
            )
            for record in await database.get_all_proofs()
        ],
    )
    owner_pack = _drop_current_run_supports_from_pack(pack, requesting_run_id=OWNER_RUN)
    future_pack = _drop_current_run_supports_from_pack(pack, requesting_run_id=FUTURE_RUN)
    owner_pack_ids = {support.proof_id for support in owner_pack.results}
    future_pack_ids = {support.proof_id for support in future_pack.results}
    assert "proof-weak" not in owner_pack_ids and "proof-strong" in owner_pack_ids
    assert "proof-weak" in future_pack_ids

    observation = _observation(tmp_path)
    observation.pruned_proof_occurrences = await env.automatically_pruned()
    observation.owning_run_context_proofs = owner_ids | owner_search | owner_pack_ids
    observation.future_run_context_proofs = future_ids & future_search & future_pack_ids
    assert_invariant(observation, "proof_pruning.owning_run_context_excludes_pruned")


@pytest.mark.asserts_law("proof_pruning.occurrence_scope_isolated", checker=True)
@pytest.mark.asyncio
async def test_pruning_one_occurrence_leaves_identical_occurrences_elsewhere_active(
    monkeypatch, tmp_path
):
    env = await _environment(monkeypatch, tmp_path)
    weak_name, weak_statement = PROOFS["proof-weak"]
    # The same theorem and Lean code, stored again from another run and source.
    twin = await env.database.add_proof_occurrence(
        _record(
            "proof-weak-twin",
            weak_name,
            weak_statement,
            run_id="other-creation-run",
            source_id="paper-two",
        )
    )
    # And once more in a separate proof store.
    other_store = ProofDatabase()
    other_store.set_base_dir(tmp_path / "other-store")
    await other_store.initialize()
    await other_store.add_proof_occurrence(_record("proof-weak", weak_name, weak_statement))
    other_revision = await other_store.get_proof_set_revision()

    await _prune_weak(env)

    target = await env.database.get_proof("proof-weak")
    twin_after = await env.database.get_proof(twin.proof_id)
    elsewhere = await other_store.get_proof("proof-weak")
    assert (
        target.canonical_lean_code_hash
        == twin_after.canonical_lean_code_hash
        == elsewhere.canonical_lean_code_hash
    )
    assert target.live_context_status == "pruned"
    assert twin_after.live_context_status == "active"
    assert elsewhere.live_context_status == "active"
    assert await other_store.get_proof_set_revision() == other_revision

    # The identical twin still reaches the owning run; the pruned occurrence still
    # reaches every other run.
    assert "proof-weak-twin" in await env.context_ids(OWNER_RUN)
    assert "proof-weak" not in await env.context_ids(OWNER_RUN)
    assert "proof-weak" in await env.context_ids("another-owning-run")
    assert weak_name in env.database.get_novel_proofs_for_injection(OWNER_RUN)
    assert weak_name in other_store.get_novel_proofs_for_injection(OWNER_RUN)

    observation = _observation(tmp_path)
    observation.canonical_occurrences = {
        target.canonical_lean_code_hash: {
            "store-a:proof-weak",
            "store-a:proof-weak-twin",
            "store-b:proof-weak",
        }
    }
    observation.pruned_proof_occurrences = {
        f"store-a:{proof_id}" for proof_id in await env.automatically_pruned()
    } | {
        "store-b:" + record.proof_id
        for record in await other_store.get_all_proofs()
        if record.live_context_status == "pruned"
    }
    assert observation.pruned_proof_occurrences == {"store-a:proof-weak"}
    assert_invariant(observation, "proof_pruning.occurrence_scope_isolated")


@pytest.mark.asserts_law("proof_pruning.commit_lifecycle_fenced", checker=True)
@pytest.mark.asyncio
async def test_accepted_prune_is_not_committed_after_stop_clear_or_changed_evidence(
    monkeypatch, tmp_path
):
    env = await _environment(monkeypatch, tmp_path)
    proposal = await env.proposal("proof-weak", "proof-strong")
    accept = env.verdict("accept", "proof-weak", "proof-strong")
    attempts = 0

    async def held_review(coordinator: ProofPruningCoordinator):
        held = HeldReply(accept)
        env.model.proposer.append(proposal)
        env.model.validator.append(held)
        task = await env.start_review(coordinator)
        await asyncio.wait_for(held.started.wait(), timeout=10)
        return held, task

    async def finish(held: HeldReply, task: asyncio.Task) -> None:
        held.release.set()
        await asyncio.wait({task}, timeout=10)
        assert task.done()

    # 1. Stop arrives while the Validator is still deciding.
    stopped = {"value": False}
    coordinator = env.coordinator(should_stop=lambda: stopped["value"])
    held, task = await held_review(coordinator)
    stopped["value"] = True
    await finish(held, task)
    await coordinator.drain(preserve_pending=False)
    attempts += 1
    assert await env.automatically_pruned() == set()

    # 2. Clear advances the lifecycle generation during validation.
    coordinator = env.coordinator()
    held, task = await held_review(coordinator)
    await coordinator.clear(2)
    await finish(held, task)
    attempts += 1
    assert await env.automatically_pruned() == set()

    # 3. The user prunes the target during validation: the proof set moved on.
    coordinator = env.coordinator()
    held, task = await held_review(coordinator)
    await env.user_set("proof-weak", "pruned")
    await finish(held, task)
    attempts += 1
    assert env.event_names()[-1] == "proof_prune_stale"
    assert (await env.database.get_proof("proof-weak")).live_context_pruned_by != AUTOMATIC_ACTOR
    await env.user_set("proof-weak", "active")

    # 4. The cited retained support leaves context during validation.
    held, task = await held_review(coordinator)
    await env.user_set("proof-strong", "pruned")
    await finish(held, task)
    attempts += 1
    assert env.event_names()[-1] == "proof_prune_stale"
    await env.user_set("proof-strong", "active")
    await coordinator.drain(preserve_pending=False)
    assert await env.automatically_pruned() == set()

    # 5. The store itself refuses an accepted intent under any other store, run or
    #    lifecycle generation than the one its snapshot was captured for.
    snapshot = await env.database.capture_pruning_snapshot(
        proof_store_id=STORE_ID,
        owning_run_id=OWNER_RUN,
        proof_run_id="proof-run-1",
        proof_run_lifecycle_generation=1,
        scope="manual",
        source_type="paper",
        source_id="paper-one",
        canonical_user_prompt="Prove the objective.",
        trigger_reasons=["three_novel_proofs"],
    )
    env.model.proposer.append(proposal)
    env.model.validator.append(accept)
    review = await ProofPruningReviewService(
        runtime_snapshot=_runtime(), scope="manual", proof_run_id="proof-run-1"
    ).review(snapshot)
    assert review.outcome == "commit_intent"
    expected = {
        "expected_proof_store_id": STORE_ID,
        "expected_proof_run_id": "proof-run-1",
        "expected_lifecycle_generation": 1,
    }
    for changed in (
        {"expected_proof_store_id": "manual:another-store"},
        {"expected_proof_run_id": "proof-run-2"},
        {"expected_lifecycle_generation": 2},
    ):
        with pytest.raises(RuntimeError, match="refresh and retry"):
            await env.database.commit_pruning_intent(
                review.commit_intent, snapshot=snapshot, **{**expected, **changed}
            )
        attempts += 1
    revision = await env.database.get_proof_set_revision()

    observation = _observation(tmp_path)
    observation.stale_prune_commit_attempts = attempts
    observation.stale_prune_mutations = len(await env.automatically_pruned())
    assert attempts == 7
    assert "proof_prune_applied" not in env.event_names()
    assert_invariant(observation, "proof_pruning.commit_lifecycle_fenced")

    # Control: the very same intent commits once every fence matches.
    updated, new_revision = await env.database.commit_pruning_intent(
        review.commit_intent, snapshot=snapshot, **expected
    )
    assert updated.live_context_status == "pruned"
    assert new_revision > revision


@pytest.mark.asserts_law(
    "proof_pruning.semantic_distinct_review_preserves_unique_routes", checker=True
)
@pytest.mark.asyncio
async def test_semantic_prune_keeps_support_provenance_and_unique_routes(monkeypatch, tmp_path):
    env = await _environment(monkeypatch, tmp_path)
    coordinator = env.coordinator()
    try:
        # A distinct proof is pruned only on cited retained support and acceptance.
        env.model.proposer.append(await env.proposal("proof-weak", "proof-strong"))
        env.model.validator.append(env.verdict("accept", "proof-weak", "proof-strong"))
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_applied"

        # A later attempt to prune the retained support itself.
        validator_calls = env.model.calls.count("validator")
        env.model.proposer.append(await env.proposal("proof-strong", "proof-extra-one"))
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_rejected"
        assert env.model.calls.count("validator") == validator_calls

        # A distinct route the Validator does not find covered stays.
        env.model.proposer.append(await env.proposal("proof-route", "proof-extra-one"))
        env.model.validator.append(env.verdict("reject", "proof-route", "proof-extra-one"))
        await env.review(coordinator)
        assert env.event_names()[-1] == "proof_prune_rejected"
    finally:
        await coordinator.drain(preserve_pending=False)

    # The exclusion and its support provenance are durable.
    reloaded = ProofDatabase()
    reloaded.set_base_dir(tmp_path / "proofs")
    await reloaded.initialize()
    pruned = await reloaded.get_proof("proof-weak")
    assert pruned.live_context_status == "pruned"
    assert pruned.live_context_pruned_by == AUTOMATIC_ACTOR
    assert pruned.live_context_prune_supporting_proof_ids == ["proof-strong"]
    owner_ids = {
        record.proof_id for record in await reloaded.get_all_proofs_for_live_context(OWNER_RUN)
    }
    assert {"proof-strong", "proof-route"} <= owner_ids

    observation = _observation(tmp_path)
    observation.pruned_proof_occurrences = await env.automatically_pruned()
    observation.owning_run_context_proofs = owner_ids
    observation.future_run_context_proofs = await env.context_ids(FUTURE_RUN)
    observation.unique_route_proofs = {"proof-route"}
    observation.semantic_prune_supports = {
        "proof-weak": set(pruned.live_context_prune_supporting_proof_ids)
    }
    observation.automatic_prune_proposals = env.event_names().count("proof_prune_proposed")
    observation.validator_prune_acceptances = env.model.accepts_served
    observation.automatic_prune_mutations = len(observation.pruned_proof_occurrences)
    assert observation.pruned_proof_occurrences == {"proof-weak"}
    assert_invariant(
        observation, "proof_pruning.semantic_distinct_review_preserves_unique_routes"
    )


async def _overflowing_candidate(
    monkeypatch,
    env: PruningEnvironment,
    coordinator: ProofPruningCoordinator,
    theorem_id: str,
):
    """Run one candidate through the real Lean pipeline until its prompt overflows."""
    candidate = ProofCandidate(theorem_id=theorem_id, statement="True")
    feedback = ProofAttemptFeedback(
        attempt=1,
        theorem_id=theorem_id,
        error_output="MANDATORY FULL SOURCE CONTEXT OVERFLOW",
        overflow_origin="local_preflight",
        prompt_tokens=12_345,
        max_input_tokens=10_000,
    )

    async def overflowing_prove(self, *args, attempt_callback=None, **kwargs):
        await attempt_callback(feedback)
        return False, "", "", [feedback]

    async def prepared(**_kwargs):
        return candidate

    async def no_smt_hint(**_kwargs):
        return None

    async def broadcast(event: str, payload: dict[str, Any]) -> None:
        env.events.append((event, payload))

    monkeypatch.setattr(ProofFormalizationAgent, "prove_candidate", overflowing_prove)
    stage = ProofVerificationStage()
    monkeypatch.setattr(stage, "_prepare_candidate", prepared)
    monkeypatch.setattr(stage, "_run_smt_check", no_smt_hint)
    return await stage._run_lean_pipeline_for_candidate(
        theorem_candidate=candidate,
        base_event={"source_type": "paper", "source_id": "paper-one", "run_id": OWNER_RUN},
        proof_label="A",
        user_prompt="Prove the objective.",
        source_type="paper",
        source_id="paper-one",
        source_content="A short source.",
        source_title="Pruning law paper",
        submitter_model="scripted-model",
        submitter_context=32_000,
        submitter_max_tokens=1_000,
        role_suffix="manual_paper",
        trigger="manual",
        novel_proofs_db=env.database,
        broadcast_fn=broadcast,
        proof_pruning_pressure_callback=coordinator.notify_context_pressure,
        run_id=OWNER_RUN,
    )


async def _settle(coordinator: ProofPruningCoordinator) -> None:
    """Wait until the coordinator has no scheduled notification or review left."""
    for _ in range(200):
        task = coordinator.active_task
        busy = bool(coordinator._notification_tasks) or (task is not None and not task.done())
        if not busy:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the pruning coordinator did not settle")


@pytest.mark.asserts_law("proof_pruning.context_overflow_truthful", checker=True)
@pytest.mark.asyncio
async def test_candidate_overflow_stays_nonfatal_and_is_never_reported_as_a_prune(
    monkeypatch, tmp_path
):
    env = await _environment(monkeypatch, tmp_path)
    coordinator = env.coordinator()
    outcomes = []
    try:
        # 1. A candidate overflows. The real pipeline reports it and asks the real
        #    coordinator for a review; the proposer declines to prune.
        outcomes.append(await _overflowing_candidate(monkeypatch, env, coordinator, "first"))
        await _settle(coordinator)
        assert "proof_prune_review_started" in env.event_names()
        assert env.event_names()[-1] == "proof_prune_no_change"
        assert await env.automatically_pruned() == set()

        # 2. A second candidate overflows while an accepted prune is still being
        #    validated, so the overflow arrives before that prune commits.
        held = HeldReply(env.verdict("accept", "proof-weak", "proof-strong"))
        env.model.proposer.append(await env.proposal("proof-weak", "proof-strong"))
        env.model.validator.append(held)
        review = await env.start_review(coordinator)
        await asyncio.wait_for(held.started.wait(), timeout=10)
        outcomes.append(await _overflowing_candidate(monkeypatch, env, coordinator, "second"))
        held.release.set()
        await asyncio.wait_for(review, timeout=10)
        await _settle(coordinator)
        applied = [payload for name, payload in env.events if name == "proof_prune_applied"]
        assert [payload["proof_id"] for payload in applied] == ["proof-weak"]
    finally:
        await coordinator.drain(preserve_pending=False)

    # 3. A pruning review whose own prompt cannot fit is a repair notice, not a prune.
    tight = env.coordinator(runtime_snapshot=_runtime(context_window=2_500), proof_run_id="proof-run-2")
    try:
        await env.review(tight)
    finally:
        await tight.drain(preserve_pending=False)
    assert env.event_names()[-1] == "proof_prune_repair_required"

    overflow_events = [payload for name, payload in env.events if name == "proof_context_overflow"]
    assert len(overflow_events) == 2
    assert all(payload["fatal"] is False for payload in overflow_events)
    # Both candidates stay failed: neither the review nor the accepted prune turned
    # an overflow into a success, and only the validated target left context.
    assert all(outcome.success is False for outcome in outcomes)
    assert all(
        ProofFormalizationAgent.is_context_overflow_feedback(outcome.attempts[-1])
        for outcome in outcomes
    )
    assert await env.automatically_pruned() == {"proof-weak"}
    assert env.model.accepts_served == 1

    observation = _observation(tmp_path)
    for name, payload in env.events:
        observation.emit(name, **payload)
    observation.pruning_success_from_context_overflow = sum(
        1 for outcome in outcomes if outcome.success
    ) + (len(applied) - env.model.accepts_served)
    assert_invariant(observation, "proof_pruning.context_overflow_truthful")
