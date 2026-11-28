"""Proof expansion wired through the router, prompt sites, stage, and export."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

import backend.shared.master_proof_expansion as expansion_module
from backend.aggregator.core.context_allocator import ContextAllocator
from backend.api.routes.proofs import _build_master_proof_bundle
from backend.autonomous.core.master_proof import MasterProofState, MasterProofStore, master_proof_key
from backend.autonomous.core.proof_verification_stage import ProofVerificationStage
from backend.autonomous.prompts.master_proof_prompts import build_master_proof_scaffold_prompt
from backend.autonomous.prompts.proof_prompts import build_proof_identification_prompt
from backend.compiler.prompts.construction_prompts import build_construction_prompt
from backend.shared.api_client_manager import APIClientManager
from backend.shared.config import system_config
from backend.shared.master_proof_context import (
    PROOF_OUTLINE_CLOSED_NOTICE,
    PROOF_OUTLINE_NOTICE,
    PROOFS_BLOCK_END,
    PROOFS_BLOCK_START,
    context_cut_notice,
    noted_context_parts,
    offered_handles,
    outline_start_line,
    proof_handle,
    render_proof_entry,
)
from backend.shared.master_proof_expansion import MASTER_PROOF_EXPANSION_EVENT
from backend.shared.models import MasterProofStep, MasterProofSummary, ModelConfig

MASTER_CODE = """import Mathlib

def weight (n : Nat) : Nat :=
  n + 1

lemma step_one (n : Nat) : n + 0 = n := by
  have h : n + 0 = n := by
    simp
  exact h

theorem master (n : Nat) : n + 0 = n := by
  exact step_one n"""
SUMMARY = MasterProofSummary(
    master_key="key",
    root_theorem_name="master",
    total_attempts=4,
    steps=[MasterProofStep(name="step_one", signature="lemma step_one (n : Nat) : n + 0 = n", failed_attempts=1)],
)
HANDLE = proof_handle(MASTER_CODE)
STEP_ONE = """lemma step_one (n : Nat) : n + 0 = n := by
  have h : n + 0 = n := by
    simp
  exact h"""

# An ordinary (non-master) verified proof whose outline hides its nested sub-proofs.
# It is large enough that its outline saves the minimum share of its code.
HELPER = """lemma helper (a b : Nat) (h : a ≤ b) : a ≤ b + 1 := by
  have h1 : b ≤ b + 1 := by
    have hb : b ≤ b := by
      exact Nat.le_refl b
    have hs : b ≤ Nat.succ b := by
      exact Nat.le_succ b
    exact Nat.le_trans hb hs
  have h0 : a ≤ b := by
    have hcopy : a ≤ b := by
      exact h
    exact hcopy
  exact le_trans h0 h1"""
INDIVIDUAL_CODE = f"""import Mathlib

{HELPER}

theorem main_result (a b : Nat) (h : a ≤ b) : a ≤ b + 2 := by
  have h2 : b + 1 ≤ b + 2 := by
    apply Nat.succ_le_succ
    exact Nat.le_succ b
  have h3 : a ≤ b + 1 := by
    have hh : a ≤ b := by
      exact h
    exact helper a b hh
  have h4 : a ≤ b + 2 := by
    have hle : a ≤ b + 1 := by
      exact h3
    have hstep : b + 1 ≤ b + 2 := by
      exact h2
    exact Nat.le_trans hle hstep
  exact h4"""
INDIVIDUAL_HANDLE = proof_handle(INDIVIDUAL_CODE)


def _master_entry() -> list[str]:
    lines, offered = render_proof_entry(
        heading="PROOF 1 [Mathematical Discovery]",
        proof_id="proof_001",
        theorem_name="master",
        theorem_statement="Adding zero is the identity.",
        lean_code=MASTER_CODE,
        proof_kind="master_proof",
        summary=SUMMARY,
    )
    assert offered
    return lines


def _individual_entry(heading: str = "PROOF 1 [Mathematical Discovery]") -> list[str]:
    lines, offered = render_proof_entry(
        heading=heading,
        proof_id="proof_002",
        theorem_name="main_result",
        theorem_statement="A bound one step up is two steps up.",
        lean_code=INDIVIDUAL_CODE,
        proof_kind="individual",
    )
    assert offered
    return lines


def _proofs_block(*entries: list[str]) -> str:
    body: list[str] = []
    for entry in entries:
        body.extend([*entry, "---"])
    return "\n".join([PROOFS_BLOCK_START, PROOF_OUTLINE_NOTICE, *body, PROOFS_BLOCK_END])


def _prompt(*entries: list[str]) -> str:
    block = _proofs_block(*(entries or (_master_entry(),)))
    return f"ROLE TASK\n{block}\nRespond with JSON."


def _response(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


def _manager(replies: list[str], seen: list[dict]) -> APIClientManager:
    manager = APIClientManager()
    manager.configure_role(
        "aggregator_submitter_1",
        ModelConfig(
            provider="openrouter", model_id="test/model", context_window=64_000, max_output_tokens=2_000
        ),
    )

    async def fake_once(*, task_id, messages, tools=None, **_kwargs):
        seen.append({"task_id": task_id, "messages": messages, "tools": tools})
        return _response(replies.pop(0))

    manager._generate_completion_once = fake_once  # type: ignore[method-assign]
    return manager


def _record_events(manager: APIClientManager) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []

    async def broadcast(event, payload):
        events.append((event, payload))

    manager.set_broadcast_callback(broadcast)
    return events


def _expansions(events: list[tuple[str, dict]]) -> list[dict]:
    return [payload for event, payload in events if event == MASTER_PROOF_EXPANSION_EVENT]


SEARCH_TOOL = [{"type": "function", "function": {"name": "search_lean_proofs", "parameters": {}}}]


@pytest.mark.asyncio
async def test_router_serves_an_expansion_request_then_returns_the_role_answer():
    seen: list[dict] = []
    manager = _manager(
        [
            json.dumps({"expand_proof": HANDLE}),
            '{"keep_declarations": ["step_one"]}',
            '{"submission": "built on step_one"}',
        ],
        seen,
    )
    events = _record_events(manager)
    prompt = _prompt()
    # The outline hides the nested proof and the definition body.
    assert "    simp" not in prompt and "def weight (n : Nat) : Nat :=\n  n + 1" not in prompt

    response = await manager.generate_completion(
        task_id="agg_sub1_001",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": prompt}],
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "built on step_one"}'
    assert len(seen) == 3
    review = seen[1]["messages"][0]["content"]
    assert "PROOF EXPANSION REVIEW" in review
    assert "def weight (n : Nat) : Nat :=\n  n + 1" in review
    reissued = seen[2]["messages"][0]["content"]
    assert STEP_ONE in reissued
    assert "def weight (n : Nat) : Nat :=\n  n + 1" not in reissued
    assert f"[end of proof {HANDLE}; its expansion was already used for this task]" in reissued
    assert offered_handles(reissued) == []
    expansion = _expansions(events)
    assert [payload["outcome"] for payload in expansion] == ["carried"]
    assert expansion[0]["role_id"] == "aggregator_submitter_1"
    assert expansion[0]["proof_kind"] == "master_proof"
    assert expansion[0]["kept_declarations"] == ["step_one"]
    assert expansion[0]["message"] == (
        "Proof expansion: the model viewed master proof `master` and carried 1 declaration into its task."
    )


@pytest.mark.asyncio
async def test_router_leaves_ordinary_answers_and_tool_calls_alone():
    seen: list[dict] = []
    manager = _manager(['{"submission": "plain"}', json.dumps({"expand_proof": HANDLE})], seen)

    plain = await manager.generate_completion(
        task_id="agg_sub1_001",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": _prompt()}],
    )
    assert plain["choices"][0]["message"]["content"] == '{"submission": "plain"}'

    # A tool-call conversation keeps its exact turns, so expansion is not offered there
    # and a request that arrives anyway is returned as-is.
    with_tools = await manager.generate_completion(
        task_id="agg_sub1_002",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": _prompt()}],
        tools=SEARCH_TOOL,
    )
    assert "expand_proof" in with_tools["choices"][0]["message"]["content"]
    assert len(seen) == 2
    tool_prompt = seen[1]["messages"][0]["content"]
    assert "expand_proof" not in tool_prompt
    assert offered_handles(tool_prompt) == []
    # A master proof stays its solved template; its offer is closed.
    assert outline_start_line(HANDLE) in tool_prompt
    assert "-- master theorem" in tool_prompt
    assert f"[closed proof {HANDLE}]" in tool_prompt
    assert "    simp" not in tool_prompt


@pytest.mark.asyncio
async def test_tool_call_gets_individual_proofs_in_full_and_master_proofs_as_closed_templates():
    seen: list[dict] = []
    manager = _manager(['{"submission": "used the proofs"}'], seen)
    events = _record_events(manager)
    prompt = _prompt(_master_entry(), _individual_entry("PROOF 2 [Mathematical Discovery]"))
    assert sorted(offered_handles(prompt)) == sorted([HANDLE, INDIVIDUAL_HANDLE])
    assert "exact Nat.le_succ b" not in prompt

    response = await manager.generate_completion(
        task_id="agg_sub1_003",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": prompt}],
        tools=SEARCH_TOOL,
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "used the proofs"}'
    assert len(seen) == 1
    sent = seen[0]["messages"][0]["content"]
    # The individual proof's whole Lean file replaces its outline.
    assert f"Lean 4 Code:\n{INDIVIDUAL_CODE}\n[closed proof {INDIVIDUAL_HANDLE}]" in sent
    assert outline_start_line(INDIVIDUAL_HANDLE) not in sent
    # The master proof keeps its outline, closed to expansion.
    assert outline_start_line(HANDLE) in sent and f"[closed proof {HANDLE}]" in sent
    assert "    simp" not in sent
    assert PROOF_OUTLINE_NOTICE not in sent and "expand_proof" not in sent
    # The master template still hides code, so the shorter explanation stays.
    assert PROOF_OUTLINE_CLOSED_NOTICE in sent
    assert offered_handles(sent) == []
    assert _expansions(events) == []


@pytest.mark.asyncio
async def test_final_turn_of_a_tool_conversation_does_not_run_expansion():
    """A final turn sent without tools still holds tool turns, so it cannot expand."""
    seen: list[dict] = []
    request = json.dumps({"expand_proof": INDIVIDUAL_HANDLE})
    manager = _manager([request], seen)
    events = _record_events(manager)
    messages = [
        {"role": "user", "content": _prompt(_master_entry(), _individual_entry("PROOF 2 [X]"))},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "wolfram_alpha_query", "arguments": '{"query": "2+2"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "4"},
    ]

    response = await manager.generate_completion(
        task_id="comp_writer_001",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=messages,
    )

    # The request is returned as-is: no review step and no re-issued call.
    assert response["choices"][0]["message"]["content"] == request
    assert len(seen) == 1
    assert _expansions(events) == []
    sent = seen[0]["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"] == messages[1]["tool_calls"] and sent[2] == messages[2]
    user = sent[0]["content"]
    assert f"Lean 4 Code:\n{INDIVIDUAL_CODE}\n[closed proof {INDIVIDUAL_HANDLE}]" in user
    assert f"[closed proof {HANDLE}]" in user
    assert PROOF_OUTLINE_NOTICE not in user
    assert all(offered_handles(str(message.get("content") or "")) == [] for message in sent)


@pytest.mark.asyncio
async def test_router_serves_expansion_of_an_individual_proof_end_to_end():
    seen: list[dict] = []
    manager = _manager(
        [
            json.dumps({"expand_proof": INDIVIDUAL_HANDLE}),
            '{"keep_declarations": ["helper"], "notes": "helper gives the first step"}',
            '{"submission": "built on helper"}',
        ],
        seen,
    )
    events = _record_events(manager)
    prompt = _prompt(_individual_entry())
    assert HELPER not in prompt

    response = await manager.generate_completion(
        task_id="agg_sub1_004",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": prompt}],
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "built on helper"}'
    assert len(seen) == 3
    review = seen[1]["messages"][0]["content"]
    assert review.startswith("PROOF EXPANSION REVIEW")
    assert f"EXPANDED PROOF {INDIVIDUAL_HANDLE} (Lean 4 verified):\n{INDIVIDUAL_CODE}" in review
    reissued = seen[2]["messages"][0]["content"]
    assert reissued.startswith("ROLE TASK\n")
    assert HELPER in reissued
    # Only the kept declaration is carried; main_result's hidden steps stay hidden.
    assert "    apply Nat.succ_le_succ" not in reissued
    assert "Your review note: helper gives the first step" in reissued
    assert f"[end of proof {INDIVIDUAL_HANDLE}; its expansion was already used for this task]" in reissued
    assert offered_handles(reissued) == []
    assert [payload["outcome"] for payload in _expansions(events)] == ["carried"]


@pytest.mark.asyncio
async def test_expansion_activity_names_an_individual_proof():
    seen: list[dict] = []
    manager = _manager(
        [
            json.dumps({"expand_proof": INDIVIDUAL_HANDLE}),
            '{"keep_declarations": []}',
            '{"submission": "the outline was enough"}',
        ],
        seen,
    )
    events = _record_events(manager)

    await manager.generate_completion(
        task_id="agg_sub1_005",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": _prompt(_individual_entry())}],
    )

    expansion = _expansions(events)
    assert len(expansion) == 1
    payload = expansion[0]
    assert payload["proof_kind"] == "individual"
    assert payload["proof_id"] == "proof_002"
    assert payload["master_proof_id"] == INDIVIDUAL_HANDLE
    assert payload["outcome"] == "nothing_carried"
    assert payload["message"].startswith("Proof expansion: the model viewed proof `main_result`")
    assert payload["message"] == (
        "Proof expansion: the model viewed proof `main_result` and carried nothing into its task."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("evidence", "action", "notice"),
    [
        (
            "Support 3 says the bound follows from monotonicity.",
            "assistant:retrieval",
            "[Assistant memory was moved to retrieval to make room for the expanded proof. "
            "Most relevant excerpts:]\nSupport 3 says the bound follows from monotonicity.",
        ),
        ("", "assistant:cut", "[Assistant memory was removed to make room for the expanded proof.]"),
    ],
)
async def test_review_fitting_displaces_assistant_memory_before_the_proofs_list(
    monkeypatch, evidence, action, notice
):
    monkeypatch.setattr(system_config, "agent_conversation_memory_enabled", False)
    seen: list[dict] = []
    manager = _manager(
        [
            json.dumps({"expand_proof": INDIVIDUAL_HANDLE}),
            '{"keep_declarations": ["helper"]}',
            '{"submission": "done"}',
        ],
        seen,
    )
    events = _record_events(manager)
    memory_context = "\n".join(
        f"Support {index}: a verified bound about natural numbers and monotone steps." for index in range(90)
    )
    task = APIClientManager._append_assistant_memory_block(_prompt(_individual_entry()), memory_context)
    assert len(task) > 6000

    # A role budget measured in characters: the task fits, but the review step
    # (task plus the whole expanded proof) only fits once Assistant memory gives way.
    limit = len(task) + 900

    def fits(prompt, *, role_config, explicit_max_tokens, role_id):
        return len(prompt) <= limit

    monkeypatch.setattr(manager, "_prompt_fits_role_budget", fits)
    retrieved: list[tuple[str, str]] = []

    async def fake_retrieve(kind, text, budget_tokens, query):
        retrieved.append((kind, text))
        return evidence

    monkeypatch.setattr(expansion_module, "retrieve_context_evidence", fake_retrieve)

    response = await manager.generate_completion(
        task_id="agg_sub1_006",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": task}],
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "done"}'
    assert len(seen) == 3
    # Only Assistant memory gave way; the proofs list was never touched.
    assert [kind for kind, _text in retrieved] == ["assistant"]
    assert "Support 42: a verified bound" in retrieved[0][1]
    review = seen[1]["messages"][0]["content"]
    assert notice in review
    assert "Support 42: a verified bound" not in review
    assert PROOFS_BLOCK_START in review and outline_start_line(INDIVIDUAL_HANDLE) in review
    assert "The verified proofs list was" not in review
    # The re-issued task is the original one, Assistant memory included.
    reissued = seen[2]["messages"][0]["content"]
    assert memory_context in reissued and HELPER in reissued
    payload = _expansions(events)[0]
    assert payload["context_actions"] == [action]
    assert payload["outcome"] == "carried"


def test_prompt_sites_record_the_context_that_can_make_room():
    brainstorm = "[SHARED TRAINING]\n" + "accepted submission text. " * 40
    files = "[FILE: paper_one.txt]\n" + "reference paper text. " * 40
    ContextAllocator._note_droppable_direct_parts([brainstorm, "[REJECTION LOG]\n" + "x" * 400, files])

    source = "brainstorm source content. " * 40
    build_proof_identification_prompt(
        user_prompt="prompt", source_type="brainstorm", source_id="topic_001", source_content=source
    )
    paper_source = "paper source content. " * 40
    build_master_proof_scaffold_prompt(
        user_prompt="prompt",
        source_type="paper",
        source_title="",
        theorem_statement="statement",
        formal_sketch="",
        full_source_content=paper_source,
        relevant_lemmas=[],
        prior_attempts=[],
    )
    noted = {(part.kind, part.text) for part in noted_context_parts()}
    assert ("brainstorms", brainstorm) in noted
    assert ("papers", files) in noted
    assert ("brainstorms", source) in noted
    assert ("papers", paper_source) in noted
    assert not any(text.startswith("[REJECTION LOG]") for _kind, text in noted)


@pytest.mark.asyncio
async def test_compiler_construction_records_the_paper_and_brainstorm():
    paper = "paper in progress. " * 40
    brainstorm = "brainstorm database entry. " * 40
    prompt = await build_construction_prompt(
        user_prompt="prompt",
        current_outline="I. Introduction",
        current_paper=paper,
        rag_evidence="",
        brainstorm_content=brainstorm,
    )
    noted = {(part.kind, part.text) for part in noted_context_parts()}
    assert ("papers", paper) in noted and ("brainstorms", brainstorm) in noted
    # Recorded text is the exact text in the prompt, so it can be located later.
    assert paper in prompt and brainstorm in prompt


@pytest.mark.asyncio
async def test_stage_reads_the_build_summary_from_the_saved_scaffold_state():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "master_proofs"

        class Database:
            def get_master_proofs_dir(self):
                return directory

        key = master_proof_key(
            run_id="run-1", source_type="brainstorm", source_id="topic_001", statement="Statement."
        )
        state = MasterProofState(
            master_key=key,
            theorem_id="thm_1",
            statement="Statement.",
            status="verified",
            root_name="master",
            scaffold_code=MASTER_CODE,
            scaffold_revision=2,
            total_attempts=5,
        )
        await MasterProofStore(directory).save(state)

        summary = await ProofVerificationStage._load_master_proof_summary(
            Database(), run_id="run-1", source_type="brainstorm", source_id="topic_001", statement="Statement."
        )
        assert (summary.master_key, summary.root_theorem_name, summary.total_attempts) == (key, "master", 5)
        missing = await ProofVerificationStage._load_master_proof_summary(
            Database(), run_id="run-2", source_type="brainstorm", source_id="topic_001", statement="Statement."
        )
        assert missing.steps == [] and missing.master_key


def test_bundle_holds_the_whole_master_proof_in_one_text_export():
    bundle = _build_master_proof_bundle(
        {
            "proof_id": "proof_001",
            "run_id": "run-1",
            "theorem_name": "master",
            "theorem_statement": "Adding zero is the identity.",
            "novelty_tier": "mathematical_discovery",
            "proof_kind": "master_proof",
            "master_proof": SUMMARY.model_dump(mode="json"),
        },
        MASTER_CODE,
    )
    assert bundle.lean_code == MASTER_CODE
    # The export outlines every declaration one layer deep, labelled by its role.
    assert (
        "-- solved step\nlemma step_one (n : Nat) : n + 0 = n := by\n"
        "  have h : n + 0 = n := by sorry  -- hidden"
    ) in bundle.solved_template
    assert "-- master theorem\ntheorem master (n : Nat) : n + 0 = n := by\n  exact step_one n" in (
        bundle.solved_template
    )
    assert [(step.name, step.failed_attempts) for step in bundle.steps] == [("step_one", 1)]
    assert bundle.steps[0].lean_code == STEP_ONE
    assert [item.name for item in bundle.supporting_declarations] == ["weight"]
    assert bundle.master_proof.total_attempts == 4


@pytest.mark.asyncio
async def test_displaced_context_is_retrieved_through_a_one_off_source_and_removed(monkeypatch):
    """The real retrieval pipeline serves the excerpt and leaves no source behind."""
    import uuid

    import chromadb

    import backend.aggregator.core.rag_manager as rag_module
    from backend.aggregator.core.rag_manager import RAGManager
    from backend.shared.master_proof_context import EPHEMERAL_RAG_SOURCE_PREFIX
    from backend.shared.master_proof_expansion import retrieve_context_evidence

    class FakeEmbeddingRoute:
        async def get_embeddings_in_space(self, texts, *, embedding_space=None, model=None):
            vectors = [
                [float(len(text) % 7 + 1), float("renewal" in text), 1.0, 0.5] for text in texts
            ]
            return vectors, embedding_space or "lm_studio:test-model"

    monkeypatch.setattr(rag_module, "api_client_manager", FakeEmbeddingRoute())
    client = chromadb.EphemeralClient()
    manager = RAGManager()
    manager.collections = {
        size: client.get_or_create_collection(
            name=f"chunks_{size}_{uuid.uuid4().hex}", metadata={"chunk_size": size}
        )
        for size in (256, 512, 768, 1024)
    }

    async def opened():
        return None

    monkeypatch.setattr(manager, "ensure_initialized", opened)
    monkeypatch.setattr(manager, "_ensure_initialized_locked", lambda: None)
    monkeypatch.setattr(rag_module, "rag_manager", manager)
    # The shared index has already chosen its embedding model.
    manager._embedding_space = "lm_studio:test-model"

    paper = "\n\n".join(
        f"Section {index}. The renewal histogram converse bounds the archive in case {index}."
        for index in range(30)
    )
    evidence = await retrieve_context_evidence("papers", paper, 400, "renewal histogram converse")

    assert "renewal histogram converse" in evidence
    assert not any(
        name.startswith(EPHEMERAL_RAG_SOURCE_PREFIX) for name in manager.document_access_order
    )
    assert not any(
        chunk.source_file.startswith(EPHEMERAL_RAG_SOURCE_PREFIX)
        for chunks in manager.chunks_by_size.values()
        for chunk in chunks
    )
    assert await retrieve_context_evidence("papers", "   ", 400, "query") == ""
    assert await retrieve_context_evidence("papers", paper, 0, "query") == ""


@pytest.mark.asyncio
async def test_certificate_marks_a_master_proof():
    from backend.api.routes.proofs import _certificate_response

    record = {
        "proof_id": "proof_001",
        "theorem_statement": "Adding zero is the identity.",
        "theorem_name": "master",
        "source_type": "brainstorm",
        "source_id": "topic_001",
        "novelty_tier": "mathematical_discovery",
        "proof_kind": "master_proof",
        "master_proof": SUMMARY.model_dump(mode="json"),
    }
    payload = json.loads((await _certificate_response(record, MASTER_CODE)).body)
    assert payload["proof_kind"] == "master_proof"
    assert payload["master_proof"]["steps"][0]["name"] == "step_one"

    individual = json.loads(
        (await _certificate_response({**record, "proof_kind": "individual"}, MASTER_CODE)).body
    )
    assert individual["proof_kind"] == "individual" and individual["master_proof"] is None


@pytest.mark.asyncio
async def test_one_off_retrieval_is_skipped_while_the_index_has_no_embedding_model(monkeypatch):
    """A one-off source must never be the one that chooses the index's embedding model."""
    import backend.aggregator.core.rag_manager as rag_module
    from backend.shared.master_proof_expansion import retrieve_context_evidence

    calls: list[str] = []

    class Index:
        _embedding_space = None
        chunks_by_size: dict = {}
        document_count = 0

        async def add_text(self, *args, **kwargs):
            calls.append("add_text")

        async def retrieve(self, *args, **kwargs):
            calls.append("retrieve")

        async def remove_document(self, *args, **kwargs):
            calls.append("remove_document")

    monkeypatch.setattr(rag_module, "rag_manager", Index())

    paper = "The renewal histogram converse bounds the archive. " * 40
    assert await retrieve_context_evidence("papers", paper, 400, "renewal") == ""
    assert calls == []


@pytest.mark.asyncio
async def test_carrying_declarations_back_cuts_assistant_memory_when_the_task_is_full(monkeypatch):
    monkeypatch.setattr(system_config, "agent_conversation_memory_enabled", False)
    seen: list[dict] = []
    manager = _manager(
        [
            json.dumps({"expand_proof": INDIVIDUAL_HANDLE}),
            '{"keep_declarations": ["helper"]}',
            '{"submission": "done"}',
        ],
        seen,
    )
    events = _record_events(manager)
    memory_context = "\n".join(
        f"Support {index}: a verified bound about natural numbers and monotone steps." for index in range(40)
    )
    task = APIClientManager._append_assistant_memory_block(_prompt(_individual_entry()), memory_context)

    # The review step fits as it is, but the task cannot take carried declarations
    # alongside Assistant memory.
    def fits(prompt, *, role_config, explicit_max_tokens, role_id):
        return not ("Support 21: a verified bound" in prompt and "Expanded context from" in prompt)

    monkeypatch.setattr(manager, "_prompt_fits_role_budget", fits)

    async def no_retrieval(kind, text, budget_tokens, query):
        raise AssertionError("the review step fits without moving context")

    monkeypatch.setattr(expansion_module, "retrieve_context_evidence", no_retrieval)

    response = await manager.generate_completion(
        task_id="agg_sub1_007",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=[{"role": "user", "content": task}],
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "done"}'
    assert len(seen) == 3
    assert "Support 21: a verified bound" in seen[1]["messages"][0]["content"]
    reissued = seen[2]["messages"][0]["content"]
    assert HELPER in reissued
    assert "Support 21: a verified bound" not in reissued
    assert context_cut_notice("assistant") in reissued
    payload = _expansions(events)[0]
    assert payload["outcome"] == "carried"
    assert payload["kept_declarations"] == ["helper"]
    assert payload["context_actions"] == ["assistant:cut"]
    assert payload["message"].endswith("To make room for the view: Assistant memory removed.")


@pytest.mark.asyncio
async def test_tool_conversation_shows_offered_proofs_the_same_way_on_every_turn(monkeypatch):
    """Each message is fitted on its own, so later turns do not change the first one."""
    seen: list[dict] = []
    manager = _manager(['{"tool": "first"}', '{"submission": "second"}'], seen)
    prompt = _prompt(_master_entry(), _individual_entry("PROOF 2 [Mathematical Discovery]"))
    # Room for the first message with its proof in full, but not for the whole
    # second-turn conversation measured together.
    limit = len(prompt) + len(INDIVIDUAL_CODE) + 200

    def fits(text, *, role_config, explicit_max_tokens, role_id):
        return len(text) <= limit

    monkeypatch.setattr(manager, "_prompt_fits_role_budget", fits)
    first_turn = [{"role": "user", "content": prompt}]
    second_turn = [
        *first_turn,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_lean_proofs", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "search result. " * 400},
    ]

    for task_id, messages in (("agg_sub1_008", first_turn), ("agg_sub1_009", second_turn)):
        await manager.generate_completion(
            task_id=task_id,
            role_id="aggregator_submitter_1",
            model="test/model",
            messages=messages,
            tools=SEARCH_TOOL,
        )

    assert len(seen) == 2
    first, second = (call["messages"][0]["content"] for call in seen)
    assert first == second
    assert f"Lean 4 Code:\n{INDIVIDUAL_CODE}\n[closed proof {INDIVIDUAL_HANDLE}]" in first
    assert seen[1]["messages"][2] == second_turn[2]


@pytest.mark.asyncio
async def test_supercharge_is_skipped_for_a_final_turn_of_a_tool_conversation():
    seen: list[dict] = []
    manager = _manager(['{"submission": "single shot"}'], seen)
    manager.configure_role(
        "aggregator_submitter_1",
        ModelConfig(
            provider="openrouter",
            model_id="test/model",
            context_window=64_000,
            max_output_tokens=2_000,
            supercharge_enabled=True,
        ),
    )
    messages = [
        {"role": "user", "content": "ROLE TASK"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "wolfram_alpha_query", "arguments": '{"query": "2+2"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "4"},
    ]

    response = await manager.generate_completion(
        task_id="comp_writer_002",
        role_id="aggregator_submitter_1",
        model="test/model",
        messages=messages,
    )

    assert response["choices"][0]["message"]["content"] == '{"submission": "single shot"}'
    assert len(seen) == 1
    assert [message["role"] for message in seen[0]["messages"]] == ["user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_a_proof_listed_only_in_assistant_memory_is_not_reported_carried_when_memory_is_cut():
    from backend.shared import master_proof_context as context

    context.clear_registered_proofs()
    code = (
        "lemma helper : True := by\n  trivial\n\n"
        "theorem main_t : True := by\n"
        + "\n".join(f"  have h{i} : True := by\n    trivial" for i in range(80))
        + "\n  trivial"
    )
    lines, offered = context.render_proof_entry(
        heading="Support 1", proof_id="p1", theorem_name="main_t", theorem_statement="True", lean_code=code
    )
    assert offered
    handle = context.offered_handles("\n".join(lines))[0]
    block = (
        f"{context.ASSISTANT_MEMORY_START}\n{context.PROOF_OUTLINE_NOTICE}\n"
        + "\n".join(lines)
        + f"\n\nUse it only when relevant, {context.ASSISTANT_MEMORY_END}"
    )
    task = "TASK: answer.\n" + "filler " * 50 + "\n\n---\n\n" + block
    limit = len(task) + 40
    sent: list[str] = []
    events: list[dict] = []

    async def generate(messages):
        sent.append(messages[0]["content"])
        if len(sent) == 1:
            return {"text": json.dumps({"expand_proof": handle})}
        return {"text": "FINAL ANSWER"}

    async def generate_review(messages):
        return {"text": json.dumps({"keep_declarations": ["helper"]})}

    async def broadcast(_name, payload):
        events.append(payload)

    call = expansion_module.ExpansionCall(
        task_id="t",
        role_id="r",
        model="m",
        messages=[{"role": "user", "content": task}],
        generate=generate,
        generate_review=generate_review,
        fits=lambda text: text.startswith("PROOF EXPANSION REVIEW") or len(text) <= limit,
        response_text=lambda response: response["text"],
        broadcast=broadcast,
    )
    result = await expansion_module.resolve_proof_expansions(call, await generate(call.messages))

    assert result == {"text": "FINAL ANSWER"}
    # Cutting Assistant memory would also cut the proof's own entry, so nothing
    # can be carried: the outcome says so instead of claiming a carried declaration.
    assert events[-1]["outcome"] == "no_room"
    assert events[-1]["kept_count"] == 0
    assert "assistant:cut" not in events[-1]["context_actions"]
    assert context.ASSISTANT_MEMORY_START in sent[-1]
