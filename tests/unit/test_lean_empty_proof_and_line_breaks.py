"""A Lean file that proves nothing is refused, and Lean line breaks survive JSON parsing."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.autonomous.agents import proof_formalization_agent
from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
from backend.leanoj.core.leanoj_coordinator import _LEANOJ_LEAN_FIELDS
from backend.shared import lean_proof_integrity
from backend.shared.json_parser import parse_json, restore_doubled_lean_line_breaks
from backend.shared.lean4_client import LeanAxiomAudit
from backend.shared.lean_proof_integrity import audit_lean_proof_axioms, validate_lean_proof_integrity
from backend.shared.models import ProofAttemptFeedback

CODE = (
    "import Mathlib\n-- setup\nuniverse u v\nunseal foo\n\n"
    "theorem t (p : Prop) (h : p) : p := by\n  exact h\n"
)


@pytest.fixture(autouse=True)
def clean_axiom_audit(monkeypatch):
    async def audit_axioms(_code, timeout=600):
        return LeanAxiomAudit(status="reported", axioms=("propext",))

    monkeypatch.setattr(
        lean_proof_integrity, "get_lean4_client", lambda: SimpleNamespace(audit_axioms=audit_axioms)
    )


@pytest.mark.parametrize(
    "code",
    [
        "import Mathlib\n",
        "import Mathlib\n#check Real.sinh_lt_sinh",
        "import Mathlib\n\n-- note\\n\\ntheorem t : True := trivial",
        "/- outer /- inner -/ theorem t : True := trivial -/",
        "import Mathlib\ninductive Tree\n| leaf : Tree",
        'def s := "theorem t : True"',
        "def my_theorem := 1",
        "attribute [local instance] Classical.propDecidable\ndef a := 1",
        "attribute [instance 100] foo",
        "inductive Tree\n| leaf\nderiving instance DecidableEq for Tree",
    ],
)
def test_accepted_file_that_proves_nothing_is_refused_only_after_lean(code):
    assert validate_lean_proof_integrity(lean_code=code).valid
    result = asyncio.run(audit_lean_proof_axioms(lean_code=code))
    assert not result.valid
    assert "proves nothing" in result.reason


@pytest.mark.parametrize(
    "code",
    [
        CODE,
        "@[simp] private lemma a : True := trivial",
        "example : True := trivial",
        "instance : Nonempty Nat := ⟨0⟩",
        "set_option maxHeartbeats 0 in theorem t : True := trivial",
        'def s := "/- -- "\ntheorem t : True := trivial',
        "def q := '\"'\ntheorem t : True := trivial",
        "-- opens /- here\ntheorem t : True := trivial\n-- closes -/",
    ],
)
def test_file_with_a_proof_passes(code):
    assert asyncio.run(audit_lean_proof_axioms(lean_code=code)).valid


def test_a_definition_only_final_answer_can_skip_the_rule_but_a_baseline_alone_cannot():
    template = {"lean_code": "def a := 1", "allowed_baseline": "def a := sorry"}
    assert asyncio.run(audit_lean_proof_axioms(**template, require_proof=False)).valid
    assert not asyncio.run(audit_lean_proof_axioms(**template)).valid


def test_an_accepted_name_lookup_fails_the_attempt_but_keeps_leans_answer():
    feedback = ProofAttemptFeedback(attempt=1, theorem_id="t", success=True)
    asyncio.run(
        proof_formalization_agent._reject_unsound_accepted_attempt(
            feedback, "#check Nat.succ", "information: Nat.succ (n : Nat) : Nat"
        )
    )
    assert not feedback.success
    assert feedback.failure_kind == "integrity_rejected"
    assert "proves nothing" in feedback.error_output
    assert "Nat.succ (n : Nat) : Nat" in feedback.error_output


@pytest.mark.parametrize("escapes", [1, 2])
@pytest.mark.parametrize("shape", ["tactic", "command", None])
def test_tactic_steps_keep_their_line_breaks(escapes, shape):
    step = "· simp\nuse 1"
    sent = step if escapes == 1 else json.dumps(step, ensure_ascii=False)[1:-1]
    entry = {shape: sent, "reasoning": "r"} if shape else sent
    parsed = parse_json(json.dumps({"theorem_header": "theorem t : p", "tactics": [entry]}))
    commands, _ = ProofFormalizationAgent._normalize_tactic_trace(parsed["tactics"])
    assert commands == [step]


def test_latex_in_a_tactic_note_stays_latex():
    parsed = parse_json(r'{"tactics": [{"tactic": "simp\nuse 1", "reasoning": "bound \nu and \notag"}]}')
    assert parsed["tactics"][0] == {"tactic": "simp\nuse 1", "reasoning": r"bound \nu and \notag"}


@pytest.mark.parametrize("escapes", [1, 2])
def test_lean_line_breaks_survive_single_and_doubled_escaping(escapes):
    code = CODE if escapes == 1 else json.dumps(CODE)[1:-1]
    reply = {"lean_code": code, "nested": [{"lean_code": code}], "tactics": [code]}
    parsed = parse_json(json.dumps(reply))
    assert parsed == {"lean_code": CODE, "nested": [{"lean_code": CODE}], "tactics": [CODE]}


def test_doubled_escaping_restores_quotes_and_string_escapes():
    code = '-- c\ntheorem t : "a\\n" = "a\\n" := rfl\nexample (A B : Set Nat) : A \\ B = A \\ B := rfl'
    assert restore_doubled_lean_line_breaks(json.dumps(code)[1:-1]) == code


@pytest.mark.parametrize(
    "code",
    [
        'theorem t : "a\\n" = "a\\n" := rfl',
        "/-- the measure \\nu -/ theorem t : True := trivial",
        "have h : a ≤ b := foo -- \\nleq",
        "def isNl (c : Char) : Bool := c == '\\n'",
        "  | '\\n' :: cs => skip cs",
        "-- uses \\n here\ntheorem t : True := trivial",
        "theorem t (A B : Set Nat) : A \\ B = A \\ B := rfl",
    ],
)
def test_legitimate_backslashes_are_untouched(code):
    assert restore_doubled_lean_line_breaks(code) == code
    assert parse_json(json.dumps({"lean_code": code}))["lean_code"] == code


def test_latex_stays_latex_beside_and_inside_lean_fields():
    raw = r'{"reasoning": "Let \nu \neq 0, \notin S", "lean_code": "/-- \nu -/\nuniverse u"}'
    parsed = parse_json(raw)
    assert parsed["reasoning"] == r"Let \nu \neq 0, \notin S"
    assert parsed["lean_code"] == "/-- \\nu -/\nuniverse u"


def test_edit_strings_are_lean_only_for_leanoj():
    raw = json.dumps({"old_string": "sorry", "new_string": "intro x\nuse x"})
    assert parse_json(raw, lean_fields=_LEANOJ_LEAN_FIELDS)["new_string"] == "intro x\nuse x"
    paper = r'{"new_string": "Let \nu be a measure."}'
    assert parse_json(paper)["new_string"] == r"Let \nu be a measure."


@pytest.mark.parametrize(
    "raw, lean_code",
    [
        (r'{"lean_code": "def f (u : Nat) :=\nu + 1"}', "def f (u : Nat) :=\nu + 1"),
        (
            r'{"lean_code": "theorem t (h : a = b) : b = a :=\neq_comm.mp h"}',
            "theorem t (h : a = b) : b = a :=\neq_comm.mp h",
        ),
        (
            r'{"lean_code": "-- bound on \nu here\ntheorem t : True := trivial"}',
            "-- bound on \\nu here\ntheorem t : True := trivial",
        ),
        (
            r'{"lean_code": "/- uses \nabla -/\nuniverse u\nu.elim"}',
            "/- uses \\nabla -/\nuniverse u\nu.elim",
        ),
    ],
)
def test_a_latex_word_is_a_line_break_in_lean_code_and_latex_in_a_comment(raw, lean_code):
    assert parse_json(raw)["lean_code"] == lean_code
