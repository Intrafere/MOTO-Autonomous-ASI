"""Registration of Lean-verified proofs with the hypothesis check and status.

Uses the real registration and novelty code with a faked proof database, a
faked novelty model, and a faked Lean client exposing
``probe_hypothesis_vacuity``; Lean never runs.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.autonomous.core import proof_novelty as novelty_module
from backend.autonomous.core import proof_registration as registration_module
from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared import lean4_client as lean4_client_module
from backend.shared.config import system_config
from backend.shared.models import ProofRecord

LEAN_CODE = "theorem cond_bound (n : Nat) (h1 : n > 5) (h2 : n < 3) : n = 7 := by omega"


class _StoreWithoutOpenTargets:
    """A proof store with no open-target support (no record_failed_candidate)."""

    def __init__(self):
        self.records: list[ProofRecord] = []
        self.failed: list[tuple] = []

    async def get_all_proofs(self):
        return list(self.records)

    def get_novel_proofs_for_injection(self, *_args):
        return ""

    async def add_proof_occurrence(self, record):
        stored = record.model_copy(update={"proof_id": f"proof_{len(self.records) + 1:03d}"})
        self.records.append(stored)
        return stored

    async def get_or_create_active_run_id(self):
        return "run-hyp"


class _FakeProofDb(_StoreWithoutOpenTargets):
    async def record_failed_candidate(self, source_id, candidate, error_summary, *_args):
        self.failed.append((source_id, candidate, error_summary))


class _FakeLean:
    def __init__(self, status="not_shown", raises: Exception | None = None):
        self.status = status
        self.raises = raises
        self.calls: list[tuple] = []

    async def probe_hypothesis_vacuity(self, lean_code, theorem_name, timeout=600):
        self.calls.append((lean_code, theorem_name, timeout))
        if self.raises:
            raise self.raises
        return SimpleNamespace(status=self.status, detail="")


class _FakeApi:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[dict] = []

    async def generate_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(self.payload)}}]}


def _novelty(**extension) -> dict:
    payload = {
        "novelty_tier": "mathematical_discovery",
        "reasoning": "A new bound.",
        "novelty_scope": "standalone",
        "group_claim": "",
        "group_proof_ids": [],
    }
    payload.update(extension)
    return payload


@pytest.fixture
def harness(monkeypatch):
    state = SimpleNamespace(lean=_FakeLean(), api=_FakeApi(_novelty(hypothesis_status="unconditional")))
    monkeypatch.setattr(system_config, "lean4_enabled", True)
    monkeypatch.setattr(lean4_client_module, "get_lean4_client", lambda: state.lean)
    monkeypatch.setattr(novelty_module, "api_client_manager", state.api)
    return state


async def _register(db, *, source_type="brainstorm", broadcasts=None, **kwargs):
    events = broadcasts if broadcasts is not None else []

    async def broadcast(event_type, payload):
        events.append((event_type, payload))

    params = dict(
        proof_database=db,
        user_prompt="Solve the open problem.",
        theorem_statement="If n > 5 and n < 3 then n = 7.",
        lean_code=LEAN_CODE,
        validator_model="validator",
        validator_context=16000,
        validator_max_tokens=1000,
        task_id="proof_novelty_hyp",
        role_id="autonomous_proof_novelty",
        source_type=source_type,
        source_id="topic_001" if source_type == "brainstorm" else "paper_001",
        theorem_name="cond_bound",
        broadcast_fn=broadcast,
    )
    params.update(kwargs)
    return await registration_module.register_verified_lean_proof(**params)


@pytest.mark.asyncio
async def test_hypothesis_fields_are_stored_and_broadcast(harness):
    harness.api.payload = _novelty(hypothesis_status="unverified", hypothesis_status_reason="Not shown.")
    db = _FakeProofDb()
    events: list = []

    registration = await _register(db, broadcasts=events)

    record = registration.record
    assert (record.hypothesis_status, record.hypothesis_status_reason, record.hypothesis_probe) == (
        "unverified",
        "Not shown.",
        "not_shown",
    )
    assert record.novelty_tier == "mathematical_discovery"
    assert harness.lean.calls == [(LEAN_CODE, "cond_bound", system_config.lean4_proof_timeout)]
    prompt = harness.api.calls[0]["messages"][0]["content"]
    assert "could not show that the hypotheses of `cond_bound` contradict" in prompt

    registered = [payload for event, payload in events if event == "novel_proof_discovered"]
    assert len(registered) == 1
    assert registered[0]["hypothesis_status"] == "unverified"
    assert registered[0]["hypothesis_status_reason"] == "Not shown."
    assert registered[0]["hypothesis_probe"] == "not_shown"
    assert db.failed == []


@pytest.mark.asyncio
async def test_probe_uses_the_files_last_theorem_without_a_registered_name(harness):
    db = _FakeProofDb()
    code = "theorem helper : True := trivial\n" + LEAN_CODE
    await _register(db, lean_code=code, theorem_name="")
    assert harness.lean.calls[0][1] == "cond_bound"


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.asyncio
async def test_lean_proved_contradiction_rates_not_novel_without_a_followup(harness):
    harness.lean.status = "contradictory"
    db = _FakeProofDb()
    events: list = []

    registration = await _register(db, broadcasts=events)

    record = registration.record
    assert record.novelty_tier == "not_novel"
    assert record.novel is False
    assert record.independent_novelty_tier == "not_novel"
    assert record.hypothesis_status == "contradictory"
    assert record.hypothesis_probe == "contradictory"
    assert "Lean 4 proved that the hypotheses of `cond_bound`" in record.hypothesis_status_reason
    known = [payload for event, payload in events if event == "known_proof_verified"]
    assert len(known) == 1 and known[0]["hypothesis_probe"] == "contradictory"
    assert not [event for event, _ in events if event == "novel_proof_discovered"]
    # Lean already proved the obstruction: no follow-up target is needed.
    assert db.failed == []


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize("status", ["contradictory", "reduces_to_solved"])
@pytest.mark.asyncio
async def test_review_judged_collapse_on_a_brainstorm_records_one_followup(harness, status):
    harness.api.payload = _novelty(hypothesis_status=status, hypothesis_status_reason="Forces n<=3.")
    db = _FakeProofDb()

    registration = await _register(db)

    record = registration.record
    assert record.novelty_tier == "not_novel"
    assert record.hypothesis_status == status
    assert record.hypothesis_probe == "not_shown"
    assert len(db.failed) == 1
    source_id, candidate, summary = db.failed[0]
    assert source_id == "topic_001"
    assert candidate.theorem_id == f"hypothesis_check_{record.proof_id}"
    assert "`cond_bound`" in candidate.statement
    assert record.theorem_statement in candidate.statement
    assert candidate.formal_sketch == "Forces n<=3."
    assert summary == "Forces n<=3."
    expected_goal = "contradict each other" if status == "contradictory" else "already-solved case"
    assert expected_goal in candidate.statement


@pytest.mark.asyncio
async def test_review_judged_collapse_on_a_paper_records_no_followup(harness):
    harness.api.payload = _novelty(hypothesis_status="contradictory", hypothesis_status_reason="r")
    db = _FakeProofDb()

    registration = await _register(db, source_type="paper")

    assert registration.record.novelty_tier == "not_novel"
    assert db.failed == []


@pytest.mark.asyncio
async def test_store_without_open_targets_still_registers_a_collapse(harness):
    harness.api.payload = _novelty(hypothesis_status="contradictory", hypothesis_status_reason="r")
    db = _StoreWithoutOpenTargets()
    assert not hasattr(db, "record_failed_candidate")
    registration = await _register(db)
    assert registration.record.hypothesis_status == "contradictory"
    assert db.failed == []


@pytest.mark.asyncio
async def test_followup_failure_never_fails_registration(harness):
    harness.api.payload = _novelty(hypothesis_status="contradictory", hypothesis_status_reason="r")

    class _BrokenDb(_FakeProofDb):
        async def record_failed_candidate(self, *_args):
            raise OSError("disk full")

    registration = await _register(_BrokenDb())
    assert registration.record.proof_id == "proof_001"


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.asyncio
async def test_probe_exception_is_unavailable_and_registration_succeeds(harness):
    harness.lean.raises = RuntimeError("lean crashed")
    db = _FakeProofDb()

    registration = await _register(db)

    assert registration.record.hypothesis_probe == "unavailable"
    assert registration.record.hypothesis_status == "unconditional"
    assert registration.record.novelty_tier == "mathematical_discovery"
    prompt = harness.api.calls[0]["messages"][0]["content"]
    assert "No automatic Lean 4 hypothesis check was run." in prompt


@pytest.mark.asyncio
async def test_unknown_probe_status_is_unavailable(harness):
    harness.lean.status = "something_else"
    registration = await _register(_FakeProofDb())
    assert registration.record.hypothesis_probe == "unavailable"


@pytest.mark.asyncio
async def test_lean_disabled_skips_the_probe(harness, monkeypatch):
    monkeypatch.setattr(system_config, "lean4_enabled", False)
    registration = await _register(_FakeProofDb())
    assert harness.lean.calls == []
    assert registration.record.hypothesis_probe == "unavailable"


@pytest.mark.asyncio
async def test_client_without_the_probe_is_unavailable(harness, monkeypatch):
    monkeypatch.setattr(lean4_client_module, "get_lean4_client", lambda: object())
    registration = await _register(_FakeProofDb())
    assert registration.record.hypothesis_probe == "unavailable"


@pytest.mark.asyncio
async def test_caller_supplied_classification_skips_probe_and_status(harness):
    registration = await _register(
        _FakeProofDb(), novelty_classification=("novel_variant", "Caller rated it.")
    )
    assert harness.lean.calls == []
    assert harness.api.calls == []
    record = registration.record
    assert (record.hypothesis_status, record.hypothesis_status_reason, record.hypothesis_probe) == (
        "",
        "",
        "",
    )


@pytest.mark.asyncio
async def test_hypothesis_fields_stay_out_of_the_local_novelty_receipt(harness):
    harness.api.payload = _novelty(hypothesis_status="unverified")
    registration = await _register(_FakeProofDb())
    provenance = registration.record.local_novelty_assessment_provenance.model_dump(mode="json")
    assert not any("hypothesis" in key for key in provenance)


# --- (9) prompt injection of an unverified conditional ----------------------


def _record(proof_id: str, name: str, status: str) -> ProofRecord:
    return ProofRecord(
        proof_id=proof_id,
        theorem_statement=f"Statement of {name}.",
        theorem_name=name,
        source_type="brainstorm",
        source_id="topic_001",
        run_id="run-hyp",
        lean_code=f"theorem {name} : True := by trivial",
        novel=True,
        novelty_tier="mathematical_discovery",
        hypothesis_status=status,
    )


CONDITIONAL_LABEL = "(CONDITIONAL: its hypotheses are not shown to hold in the open case)"


@pytest.mark.asyncio
async def test_injection_labels_only_unverified_conditionals():
    with tempfile.TemporaryDirectory() as tmp:
        database = ProofDatabase()
        database.set_base_dir(Path(tmp) / "proofs")
        await database.initialize()
        await database.add_proof_occurrence(_record("proof_cond", "cond_thm", "unverified"))
        await database.add_proof_occurrence(_record("proof_live", "live_thm", "shown_live"))
        await database.add_proof_occurrence(_record("proof_plain", "plain_thm", "unconditional"))

        stored = {proof.theorem_name: proof for proof in await database.get_all_proofs()}
        context = database.get_novel_proofs_for_injection("run-hyp")

    assert stored["cond_thm"].hypothesis_status == "unverified"
    assert context.count(CONDITIONAL_LABEL) == 1
    labelled_line = next(line for line in context.splitlines() if CONDITIONAL_LABEL in line)
    assert "Statement of cond_thm." in labelled_line or "cond_thm" in labelled_line
    for line in context.splitlines():
        if "live_thm" in line or "plain_thm" in line:
            assert CONDITIONAL_LABEL not in line


@pytest.mark.asyncio
async def test_proof_library_entries_carry_the_hypothesis_fields():
    # The historical Proof Library builds its entries field by field; the
    # hypothesis status must reach it, or the history cards never show it.
    with tempfile.TemporaryDirectory() as tmp:
        proofs_dir = Path(tmp) / "proofs"
        database = ProofDatabase()
        database.set_base_dir(proofs_dir)
        await database.initialize()
        record = _record("proof_cond", "cond_thm", "contradictory").model_copy(
            update={
                "hypothesis_status_reason": "n > 5 and n < 3 cannot both hold.",
                "hypothesis_probe": "contradictory",
            }
        )
        await database.add_proof_occurrence(record)
        entries = await database._list_proofs_from_directory(proofs_dir, "session-x", "all")

    assert len(entries) == 1
    assert entries[0]["hypothesis_status"] == "contradictory"
    assert entries[0]["hypothesis_status_reason"] == "n > 5 and n < 3 cannot both hold."
    assert entries[0]["hypothesis_probe"] == "contradictory"
