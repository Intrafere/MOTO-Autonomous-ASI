from types import SimpleNamespace

import pytest

from backend.shared.solution_path import (
    ReviewDecision,
    RouteEdit,
    RouteStep,
    SolutionPathEngine,
    SolutionPlan,
    SolutionRoute,
    validator_instruction,
)
from backend.shared.solution_path import evidence
from backend.shared.solution_path.evidence import (
    EvidenceContext,
    EvidenceKind,
    ResolvedEvidence,
    evidence_instruction,
    register_evidence_kind,
    resolve_ref,
    unregister_evidence_kind,
)


@pytest.fixture
def test_kind():
    """A made-up output type: adding one is a single registry entry."""
    stored = {"item_1": "First stored item"}

    async def resolve(context, item_id):
        title = stored.get(item_id)
        return ResolvedEvidence(strength="Checked by test", title=title, verified=True) if title else None

    register_evidence_kind(EvidenceKind("test_output", "T", "test item id", resolve))
    try:
        yield stored
    finally:
        unregister_evidence_kind("T")


def step_with(*refs, title="step", step_id="s1"):
    return RouteStep.model_validate({"step_id": step_id, "title": title, "evidence": list(refs)})


def test_malformed_evidence_never_invalidates_a_step():
    step = RouteStep.model_validate(
        {"title": "t", "evidence": ["F:proof_001", 7, None, {"nope": 1}, {"ref": " P:paper_1 "}, ""]}
    )
    assert [item.ref for item in step.evidence] == ["F:proof_001", "P:paper_1"]
    assert RouteStep.model_validate({"title": "t", "evidence": "F:proof_001"}).evidence == []


def test_unusable_evidence_labels_never_invalidate_a_step_and_stored_labels_survive():
    step = step_with(
        {"ref": "F:a", "title": "x" * 200, "strength": "y" * 90, "kind": None, "verified": "maybe", "carried": None}
    )
    item = step.evidence[0]
    assert (item.ref, item.title, item.strength, item.kind) == ("F:a", "x" * 160, "y" * 80, "")
    assert item.verified is False and item.carried is False

    stored = step_with(
        {"ref": "F:b", "kind": "proof", "strength": "Lean-verified", "title": "T", "verified": True, "carried": True}
    )
    assert RouteStep.model_validate(stored.model_dump(mode="json")) == stored


def test_a_registered_kind_reaches_the_prompt_sentence(test_kind):
    assert '"T:<test item id>"' in evidence_instruction()
    assert '"T:<test item id>"' in validator_instruction()
    with pytest.raises(ValueError):
        register_evidence_kind(EvidenceKind("other", "T", "x", lambda *_: None))


@pytest.mark.asyncio
async def test_labels_come_from_the_stored_item_and_unknown_ids_are_dropped(tmp_path, test_kind):
    async def reviewer(proposal, plan):
        # What the reviewer is shown is already checked.
        assert [item.ref for item in proposal.route.steps[0].evidence] == ["T:item_1"]
        return ReviewDecision(decision="approve")

    engine = SolutionPathEngine(tmp_path, "run-evidence", reviewer)
    forged = {"ref": "T:missing", "strength": "Lean-verified", "verified": True}
    claimed = {"ref": "t: item_1", "strength": "model words", "verified": False, "title": "model title"}
    route = SolutionRoute(steps=[step_with(claimed, forged, "X:item_1", "T:item_1", "not a ref")])
    await engine.propose(route, main_route="Main")
    await engine.wait_idle()

    (item,) = engine.state.plan.route.steps[0].evidence
    assert (item.ref, item.kind, item.strength, item.title, item.verified, item.carried) == (
        "T:item_1", "test_output", "Checked by test", "First stored item", True, False,
    )
    restored = SolutionPathEngine(tmp_path, "run-evidence", reviewer)
    assert restored.state.plan.route.steps[0].evidence[0].strength == "Checked by test"


@pytest.mark.asyncio
async def test_reviewer_edits_are_checked_and_removed_items_lose_their_label(tmp_path, test_kind):
    async def reviewer(proposal, plan):
        if plan is None:
            return ReviewDecision(
                decision="approve",
                edits=[
                    RouteEdit(
                        operation="add",
                        step=step_with("T:item_1", {"ref": "T:gone", "verified": True}, step_id="s2"),
                    )
                ],
            )
        return ReviewDecision(decision="approve")

    engine = SolutionPathEngine(tmp_path, "run-evidence-edit", reviewer)
    await engine.propose(SolutionRoute(steps=[step_with()]), main_route="Main")
    await engine.wait_idle()
    added = engine.state.plan.route.steps[1]
    assert [item.ref for item in added.evidence] == ["T:item_1"]

    test_kind.clear()
    await engine.propose(engine.state.plan.route, main_route="Main")
    await engine.wait_idle()
    assert engine.state.plan.revision == 2
    assert engine.state.plan.route.steps[1].evidence == []


@pytest.mark.asyncio
async def test_carried_over_evidence_stays_visible_but_cannot_be_cited_again(tmp_path, test_kind):
    async def reviewer(proposal, plan):
        return ReviewDecision(decision="approve")

    first = SolutionPathEngine(tmp_path, "run-ep1", reviewer)
    await first.propose(SolutionRoute(steps=[step_with("T:item_1")]), main_route="Main")
    await first.wait_idle()

    test_kind.clear()  # the next episode's session has its own items
    second = SolutionPathEngine(tmp_path, "run-ep2", reviewer)
    assert await second.adopt_plan(first.state.plan) is True
    (carried,) = second.state.plan.route.steps[0].evidence
    assert carried.carried and carried.ref == "earlier:T:item_1" and carried.verified

    # A proposal that copies the plan keeps the carried record on its step, but
    # the same reference on another step is not trusted.
    copied = second.state.plan.route.model_copy(deep=True)
    copied.steps.append(step_with({"ref": "earlier:T:item_1", "verified": True}, step_id="other"))
    await second.propose(copied, main_route="Main")
    await second.wait_idle()
    steps = second.state.plan.route.steps
    assert [item.ref for item in steps[0].evidence] == ["earlier:T:item_1"]
    assert steps[1].evidence == []


@pytest.mark.asyncio
async def test_built_in_kinds_read_the_runs_own_stores(monkeypatch):
    from backend.aggregator.memory.shared_training import shared_training_memory
    from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
    from backend.autonomous.memory.paper_library import paper_library
    from backend.autonomous.memory.proof_database import manual_proof_database, proof_database

    records = {
        "proof_001": SimpleNamespace(proof_id="proof_001", theorem_name="main", hypothesis_status=""),
        "proof_002": SimpleNamespace(proof_id="proof_002", theorem_name="cond", hypothesis_status="unverified"),
        "proof_003": SimpleNamespace(
            proof_id="proof_003", theorem_name="hidden", live_context_status="pruned"
        ),
    }

    async def get_proof(proof_id):
        return records.get(proof_id)

    async def get_all_proofs(*_, **__):
        return list(records.values())

    async def get_paper(paper_id, **_):
        return {
            "paper_1": SimpleNamespace(status="complete", title="A paper"),
            "paper_2": SimpleNamespace(status="pruned", title="Pruned"),
        }.get(paper_id)

    async def get_topic(topic_id):
        return {
            "topic_001": SimpleNamespace(submission_count=4, topic_prompt="A topic"),
            "topic_002": SimpleNamespace(submission_count=0, topic_prompt="Empty"),
        }.get(topic_id)

    async def get_submission(number):
        return "An accepted idea" if number == 3 else None

    monkeypatch.setattr(proof_database, "get_proof", get_proof)
    monkeypatch.setattr(manual_proof_database, "get_proof", get_proof)
    monkeypatch.setattr(proof_database, "get_all_proofs", get_all_proofs)
    monkeypatch.setattr(manual_proof_database, "get_all_proofs", get_all_proofs)
    monkeypatch.setattr(paper_library, "get_metadata", get_paper)
    monkeypatch.setattr(brainstorm_memory, "get_metadata", get_topic)
    monkeypatch.setattr(shared_training_memory, "get_submission_content", get_submission)

    auto = EvidenceContext("autonomous", "run")
    manual = EvidenceContext("aggregator", "run")

    plain = await resolve_ref("F:proof_001", auto)
    assert (plain.strength, plain.verified, plain.kind) == ("Lean-verified", True, "proof")
    assert (await resolve_ref("F:proof_002", auto)).strength == "Lean-verified (conditional)"
    assert await resolve_ref("F:proof_003", auto) is None
    assert await resolve_ref("F:proof_404", auto) is None
    # A short proof is shown without an ID, so its theorem name also names it.
    assert (await resolve_ref("F:cond", auto)).ref == "F:proof_002"
    assert await resolve_ref("F:hidden", auto) is None

    paper = await resolve_ref("P:paper_1", auto)
    assert (paper.strength, paper.verified, paper.title) == ("Written up in a paper", False, "A paper")
    assert await resolve_ref("P:paper_2", auto) is None
    assert await resolve_ref("P:paper_1", manual) is None

    assert (await resolve_ref("B:topic_001", auto)).strength == "Validator-accepted brainstorm ideas"
    assert await resolve_ref("B:topic_002", auto) is None

    idea = await resolve_ref("S:3", manual)
    assert (idea.strength, idea.verified) == ("Validator-accepted idea", False)
    assert await resolve_ref("S:4", manual) is None
    assert (await resolve_ref("F:proof_001", manual)).verified


@pytest.mark.asyncio
async def test_a_failing_resolver_only_drops_that_reference(test_kind):
    async def broken(context, item_id):
        raise RuntimeError("store unavailable")

    register_evidence_kind(EvidenceKind("broken", "Z", "x", broken))
    try:
        route = SolutionRoute(steps=[step_with("Z:1", "T:item_1")])
        await evidence.resolve_route(route, EvidenceContext("autonomous", "run"))
        assert [item.ref for item in route.steps[0].evidence] == ["T:item_1"]
    finally:
        unregister_evidence_kind("Z")


def test_the_plan_model_round_trips_evidence():
    plan = SolutionPlan(run_id="r", main_route="m", route=SolutionRoute(steps=[step_with("T:item_1")]))
    assert SolutionPlan.model_validate_json(plan.model_dump_json()).route.steps[0].evidence[0].ref == "T:item_1"


@pytest.mark.asyncio
async def test_a_proof_handle_is_matched_to_this_runs_own_record(monkeypatch):
    from backend.autonomous.memory.proof_database import proof_database
    from backend.shared.master_proof_context import clear_registered_proofs, register_proof

    own_code = "theorem own : True := trivial"
    other_code = "theorem other : True := by trivial"
    record = SimpleNamespace(
        proof_id="proof_001", theorem_name="own", hypothesis_status="unverified", lean_code=own_code
    )

    async def get_proof(proof_id):
        return record if proof_id == "proof_001" else None

    monkeypatch.setattr(proof_database, "get_proof", get_proof)
    clear_registered_proofs()
    try:
        own = register_proof(
            proof_id="proof_001", theorem_name="own", theorem_statement="True", lean_code=own_code
        )
        # Another session's proof with the same number must not take this record's label.
        other = register_proof(
            proof_id="proof_001", theorem_name="other", theorem_statement="True", lean_code=other_code
        )
        context = EvidenceContext("autonomous", "run")
        mine = await resolve_ref(f"F:{own}", context)
        assert (mine.ref, mine.strength) == ("F:proof_001", "Lean-verified (conditional)")
        theirs = await resolve_ref(f"F:{other}", context)
        assert (theirs.ref, theirs.strength, theirs.title) == (
            f"F:{other}", "Lean-verified (proof history)", "other",
        )
        assert await resolve_ref("F:pf_000000000000", context) is None
    finally:
        clear_registered_proofs()


@pytest.mark.asyncio
async def test_autonomous_ideas_and_earlier_episode_items_resolve(monkeypatch):
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.autonomous.core.autonomous_director import autonomous_director
    from backend.autonomous.memory import director_episode_archive
    from backend.autonomous.memory.brainstorm_memory import brainstorm_memory

    async def get_topic(topic_id):
        return SimpleNamespace(submission_count=2, topic_prompt="A topic") if topic_id == "topic_001" else None

    async def get_ideas(topic_id, **_):
        return [{"number": 2, "content": "Second idea"}] if topic_id == "topic_001" else []

    monkeypatch.setattr(brainstorm_memory, "get_metadata", get_topic)
    monkeypatch.setattr(brainstorm_memory, "get_submissions_list", get_ideas)
    monkeypatch.setattr(autonomous_coordinator, "_current_topic_id", "topic_001")
    monkeypatch.setattr(autonomous_coordinator._state, "current_tier", "tier1_aggregation")
    context = EvidenceContext("autonomous", "run")

    bare = await resolve_ref("S:2", context)
    assert (bare.ref, bare.strength, bare.title) == ("S:topic_001#2", "Validator-accepted idea", "Second idea")
    assert (await resolve_ref("S:topic_001#2", context)).ref == "S:topic_001#2"
    assert await resolve_ref("S:5", context) is None
    # Topic and title exploration number their own candidates; those are not ideas of the topic.
    monkeypatch.setattr(autonomous_coordinator._state, "current_tier", "topic_exploration")
    assert await resolve_ref("S:2", context) is None

    monkeypatch.setattr(
        autonomous_director, "earlier_episode_sessions",
        lambda: [{"episode": 2, "session_id": "old_session"}],
    )

    async def proof_detail(session_id, proof_id):
        if (session_id, proof_id) == ("old_session", "proof_004"):
            return {"theorem_name": "old_result", "hypothesis_status": ""}
        return None

    async def list_papers(session_id):
        return [SimpleNamespace(paper_id="paper_1", status="complete", title="Old paper")]

    monkeypatch.setattr(director_episode_archive, "proof_detail", proof_detail)
    monkeypatch.setattr(director_episode_archive, "list_papers", list_papers)

    proof = await resolve_ref("F:ep2_proof_004", context)
    assert (proof.ref, proof.strength, proof.title) == ("F:ep2_proof_004", "Lean-verified", "old_result")
    assert await resolve_ref("F:ep3_proof_004", context) is None
    assert await resolve_ref("F:ep2_proof_009", context) is None
    assert (await resolve_ref("P:ep2_paper_1", context)).title == "Old paper"
    assert await resolve_ref("P:ep2_paper_9", context) is None


@pytest.mark.asyncio
async def test_a_reviewer_update_keeps_the_replaced_steps_carried_evidence(tmp_path, test_kind):
    async def approve(proposal, plan):
        return ReviewDecision(decision="approve")

    first = SolutionPathEngine(tmp_path, "run-upd-1", approve)
    await first.propose(SolutionRoute(steps=[step_with("T:item_1")]), main_route="Main")
    await first.wait_idle()
    test_kind.clear()

    async def update(proposal, plan):
        replacement = RouteStep.model_validate(
            {"title": "reworded", "evidence": [{"ref": "earlier:T:item_1"}]}
        )
        return ReviewDecision(
            decision="approve", edits=[RouteEdit(operation="update", step_id="s1", step=replacement)]
        )

    second = SolutionPathEngine(tmp_path, "run-upd-2", update)
    assert await second.adopt_plan(first.state.plan)
    await second.propose(second.state.plan.route, main_route="Main")
    await second.wait_idle()
    (step,) = second.state.plan.route.steps
    assert step.title == "reworded"
    assert [(item.ref, item.carried, item.verified) for item in step.evidence] == [
        ("earlier:T:item_1", True, True)
    ]
