"""Proof devices are rejected inside the attempt loop, with feedback for the next attempt."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.autonomous.agents import proof_formalization_agent as formalization_module
from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
from backend.shared import brainstorm_proof_gate, lean_proof_integrity
from backend.shared.lean4_client import LeanAxiomAudit
from backend.shared.lean_proof_integrity import find_proof_shortcuts, validate_lean_proof_integrity
from backend.shared.models import ProofCandidate


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("theorem t : 2 + 2 = 4 := by native_decide", {"native_decide"}),
        ("theorem t : 2 + 2 = 4 := by decide +native", {"decide +native"}),
        ("theorem t : 2 + 2 = 4 := by decide (+native)", {"decide +native"}),
        ("theorem t : True := trivial\n#exit\ntheorem u : False := sorry", {"#exit"}),
    ],
)
def test_source_shortcuts_are_found(code: str, expected: set[str]) -> None:
    assert find_proof_shortcuts(code) == expected


@pytest.mark.parametrize(
    "code",
    [
        "-- native_decide would be wrong here\ntheorem t : True := trivial",
        "/- #exit -/\ntheorem t : True := trivial",
        'def s : String := "native_decide"\ntheorem t : True := trivial',
        "theorem my_native_decide_free : True := trivial",
        "theorem t : True := by decide",
    ],
)
def test_comments_strings_and_names_are_not_shortcuts(code: str) -> None:
    assert find_proof_shortcuts(code) == set()
    assert validate_lean_proof_integrity(lean_code=code).valid


def test_shortcut_is_rejected_with_kernel_checked_advice() -> None:
    result = validate_lean_proof_integrity(lean_code="theorem t : 2 + 2 = 4 := by native_decide")

    assert not result.valid
    assert result.category == "forbidden_proof_shortcut"
    assert "before Lean ran" in result.reason
    assert "kernel-checked" in result.reason


def test_exit_is_rejected_with_complete_file_advice() -> None:
    result = validate_lean_proof_integrity(lean_code="theorem t : True := trivial\n#exit")

    assert not result.valid
    assert "`#exit`" in result.reason


def test_shortcut_already_in_the_baseline_is_allowed() -> None:
    template = "theorem given : 2 + 2 = 4 := by native_decide\n"

    assert validate_lean_proof_integrity(
        lean_code=template + "theorem t : True := trivial",
        allowed_baseline=template,
    ).valid


def _candidate() -> ProofCandidate:
    return ProofCandidate(
        theorem_id="integrity-loop",
        statement="2 + 2 = 4",
        formal_sketch="Compute.",
        expected_novelty_tier="novel_variant",
        prompt_relevance_rationale="Test.",
        novelty_rationale="Test.",
        why_not_standard_known_result="Test.",
    )


def _reply(lean_code: str) -> dict:
    content = json.dumps({"theorem_name": "t", "lean_code": lean_code, "reasoning": "r"})
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def _patch_agent(monkeypatch, replies, *, lean_checks, audits) -> list[str]:
    prompts: list[str] = []

    async def fake_completion(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return _reply(replies.pop(0))

    async def fake_check(code, **_kwargs):
        lean_checks.append(code)
        return SimpleNamespace(success=True, error_output="", goal_states="", checked_source=code)

    async def fake_audit(code, timeout=600):
        return audits.pop(0)

    monkeypatch.setattr(formalization_module, "_latest_assistant_pack_for_lean_attempts", lambda: ("", "", []))
    monkeypatch.setattr(formalization_module.api_client_manager, "generate_completion", fake_completion)
    monkeypatch.setattr(
        formalization_module, "get_lean4_client", lambda: SimpleNamespace(check_proof=fake_check)
    )
    monkeypatch.setattr(
        lean_proof_integrity, "get_lean4_client", lambda: SimpleNamespace(audit_axioms=fake_audit)
    )
    return prompts


def _prove(max_attempts: int):
    agent = ProofFormalizationAgent(
        model_id="fake-model",
        context_window=16_000,
        max_output_tokens=1_000,
        role_id="autonomous_proof_paper",
    )
    return asyncio.run(
        agent.prove_candidate(
            user_research_prompt="Prove it.",
            source_type="paper",
            theorem_candidate=_candidate(),
            source_content="source",
            max_attempts=max_attempts,
        )
    )


def test_source_shortcut_fails_the_attempt_before_lean_and_feeds_the_next(monkeypatch) -> None:
    lean_checks: list[str] = []
    clean = "import Mathlib\n\ntheorem t : 2 + 2 = 4 := by norm_num"
    prompts = _patch_agent(
        monkeypatch,
        ["import Mathlib\n\ntheorem t : 2 + 2 = 4 := by native_decide", clean],
        lean_checks=lean_checks,
        audits=[LeanAxiomAudit(status="reported", axioms=("propext",))],
    )

    success, _, code, attempts = _prove(max_attempts=2)

    assert success and code == clean
    assert lean_checks == [clean]
    first = attempts[0]
    assert not first.success and not first.lean_was_run
    assert first.failure_kind == "integrity_rejected"
    assert "native_decide" in prompts[1] and "kernel-checked" in prompts[1]


def test_kernel_audit_rejection_fails_the_attempt_and_feeds_the_next(monkeypatch) -> None:
    lean_checks: list[str] = []
    prompts = _patch_agent(
        monkeypatch,
        [
            "import Mathlib\n\ntheorem t : 2 + 2 = 4 := Imported.fake",
            "import Mathlib\n\ntheorem t : 2 + 2 = 4 := by norm_num",
        ],
        lean_checks=lean_checks,
        audits=[
            LeanAxiomAudit(status="reported", axioms=("Imported.fake",)),
            LeanAxiomAudit(status="reported", axioms=("propext",)),
        ],
    )

    success, _, _, attempts = _prove(max_attempts=2)

    assert success
    assert len(lean_checks) == 2
    first = attempts[0]
    assert not first.success and first.lean_was_run
    assert first.failure_kind == "integrity_rejected"
    assert first.compile_receipt is None
    assert "Imported.fake" in prompts[1]


def test_rejections_use_up_the_attempt_budget(monkeypatch) -> None:
    lean_checks: list[str] = []
    _patch_agent(
        monkeypatch,
        ["theorem t : 2 + 2 = 4 := by native_decide"] * 2,
        lean_checks=lean_checks,
        audits=[],
    )

    success, _, _, attempts = _prove(max_attempts=2)

    assert not success
    assert lean_checks == []
    assert [attempt.failure_kind for attempt in attempts] == ["integrity_rejected"] * 2


def test_brainstorm_gate_rejects_a_shortcut_before_lean(monkeypatch) -> None:
    async def must_not_check(*_args, **_kwargs):
        raise AssertionError("Lean must not run for a source-level shortcut")

    monkeypatch.setattr(
        brainstorm_proof_gate, "get_lean4_client", lambda: SimpleNamespace(check_proof=must_not_check)
    )

    result = asyncio.run(
        brainstorm_proof_gate.verify_brainstorm_proof_candidate(
            parsed={
                "submission_type": "lean_proof",
                "theorem_statement": "2 + 2 = 4",
                "formal_sketch": "Compute.",
                "theorem_name": "t",
                "expected_novelty_tier": "novel_variant",
                "prompt_relevance_rationale": "Test.",
                "novelty_rationale": "Test.",
                "why_not_standard_known_result": "Test.",
                "lean_code": "theorem t : 2 + 2 = 4 := by native_decide",
                "reasoning": "r",
            },
            user_prompt="Prove it.",
            source_context="",
            role_id="r",
            model_id="m",
            max_tokens=100,
            validator_model="",
            validator_context=0,
            validator_max_tokens=0,
            validator_role_id="v",
            task_id_prefix="t",
            max_attempts=1,
        )
    )

    assert not result.accepted
    assert result.attempts[0].error_output.startswith("LEAN PROOF INTEGRITY REJECTED before Lean ran")
