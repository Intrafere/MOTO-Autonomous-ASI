"""Regression tests for fixes found by auditing the hypothesis-status upgrade."""

from __future__ import annotations

import pytest

from backend.autonomous.core import proof_registration as registration_module
from backend.autonomous.core.proof_novelty import ProofNoveltyAssessment, apply_hypothesis_status
from backend.autonomous.prompts.proof_prompts import (
    build_proof_candidate_list_validation_prompt,
    build_proof_identification_prompt,
    build_proof_novelty_prompt,
    format_failure_hints_for_injection,
)
from backend.shared.lean4_client import (
    _build_hypothesis_probe_source,
    _parse_hypothesis_probe_output,
)
from backend.shared.models import FailedProofCandidate, ProofRecord

MARKER = "MOTO_HYPOTHESIS_PROBE_test"

HELPER_AND_MAIN = """import Mathlib

theorem helper (x : Nat) (h1 : x > 5) (h2 : x < 3) : x = 7 := by omega

/-- The main result. -/
theorem main_result (y : Nat) (hy : y > 0) : y >= 1 := by omega
"""


# The checked theorem is always the main (last) theorem.


@pytest.mark.parametrize(
    "given, expected",
    [
        ("", "main_result"),
        ("main_result", "main_result"),
        ("MOTO.main_result", "main_result"),
        ("Final Proof Solver Submission", "main_result"),
        ("brainstorm_proof_1_abcd", "main_result"),
    ],
)
def test_probed_name_is_the_main_theorem(given, expected):
    assert registration_module._probed_theorem_name(HELPER_AND_MAIN, given) == expected


def test_a_name_pointing_at_a_helper_skips_the_check():
    # A vacuous case-elimination helper must never stand in for the main theorem.
    assert registration_module._probed_theorem_name(HELPER_AND_MAIN, "helper") == ""


def test_no_theorem_means_no_check():
    assert registration_module._probed_theorem_name("def f : Nat := 1\n", "f") == ""


# Impossibility results are never collapsed.


@pytest.mark.parametrize("status", ["contradictory", "reduces_to_solved"])
def test_impossibility_result_is_not_collapsed(status):
    assessment = ProofNoveltyAssessment(
        novelty_tier="mathematical_discovery",
        reasoning="An obstruction.",
        hypothesis_status=status,
        hypothesis_status_reason="H cannot hold, which is what it proves.",
    )
    result = apply_hypothesis_status(assessment, hypothesis_probe="not_applicable")
    assert result.novelty_tier == "mathematical_discovery"
    assert result.hypothesis_status == "unverified"
    assert result.hypothesis_status_reason == ""
    assert result.hypothesis_probe == "not_applicable"
    assert result.reasoning == "An obstruction."


def _record(**fields) -> ProofRecord:
    base = dict(
        proof_id="proof_009",
        theorem_statement="No set satisfies H.",
        theorem_name="obstruction",
        source_type="brainstorm",
        source_id="topic_001",
        lean_code="theorem obstruction : True := trivial",
        hypothesis_status="contradictory",
        hypothesis_status_reason="H forces n < 0.",
    )
    base.update(fields)
    return ProofRecord(**base)


class _Targets:
    def __init__(self):
        self.failed = []

    async def record_failed_candidate(self, source_id, candidate, error_summary, *_args):
        self.failed.append((source_id, candidate, error_summary))


@pytest.mark.asyncio
async def test_no_followup_for_an_impossibility_result():
    db = _Targets()
    await registration_module._record_hypothesis_followup_target(
        db, _record(hypothesis_probe="not_applicable")
    )
    assert db.failed == []


@pytest.mark.asyncio
async def test_followup_puts_the_theorem_and_reason_where_hints_show_them():
    db = _Targets()
    await registration_module._record_hypothesis_followup_target(db, _record(hypothesis_probe="not_shown"))

    [(source_id, candidate, summary)] = db.failed
    assert source_id == "topic_001"
    assert candidate.statement.startswith("Prove the hypotheses of `obstruction` contradict each other: ")
    assert candidate.statement.endswith("No set satisfies H.")
    assert summary == "H forces n < 0."

    hint = FailedProofCandidate(
        source_brainstorm_id=source_id,
        theorem_id=candidate.theorem_id,
        theorem_statement=candidate.statement,
        error_summary=summary,
    )
    rendered = format_failure_hints_for_injection([hint])
    assert "No set satisfies H." in rendered
    assert "Not a Lean failure. Why its hypotheses fail: H forces n < 0." in rendered
    assert "Lean 4 failure summary" not in rendered


def test_ordinary_failed_targets_keep_the_lean_failure_label():
    hint = FailedProofCandidate(
        source_brainstorm_id="topic_001",
        theorem_id="thm_1",
        theorem_statement="A target.",
        error_summary="unsolved goals",
    )
    rendered = format_failure_hints_for_injection([hint])
    assert "Lean 4 failure summary: unsolved goals" in rendered


# Duplicate events carry the hypothesis fields.


@pytest.mark.asyncio
async def test_duplicate_event_carries_the_hypothesis_fields():
    events = []

    async def broadcast(event_type, payload):
        events.append((event_type, payload))

    await registration_module._broadcast_duplicate_proof(
        broadcast_fn=broadcast,
        record=_record(hypothesis_probe="not_shown"),
        base_event=None,
    )
    [(event_type, payload)] = events
    assert event_type == "proof_registration_duplicate"
    assert payload["hypothesis_status"] == "contradictory"
    assert payload["hypothesis_status_reason"] == "H forces n < 0."
    assert payload["hypothesis_probe"] == "not_shown"


# Collapsed proofs are left out of group-novelty candidates.


class _GroupStore:
    def __init__(self, proofs):
        self.proofs = proofs

    async def get_all_proofs(self):
        return self.proofs


@pytest.mark.asyncio
async def test_collapsed_proofs_are_not_group_candidates():
    proofs = [
        _record(proof_id="proof_live", run_id="run-1", hypothesis_status="unconditional"),
        _record(proof_id="proof_vacuous", run_id="run-1", hypothesis_status="contradictory"),
        _record(proof_id="proof_solved", run_id="run-1", hypothesis_status="reduces_to_solved"),
    ]
    text, ids = await registration_module._verified_group_candidates_for_run(
        _GroupStore(proofs), run_id="run-1"
    )
    assert ids == frozenset({"proof_live"})
    assert "proof_vacuous" not in text and "proof_solved" not in text


# The Lean check.


def test_probe_parses_its_tactics_at_run_time_with_a_core_fallback():
    source = _build_hypothesis_probe_source("theorem t (h : 1 = 2) : False := by omega\n", "t", MARKER)
    assert "Parser.runParserCategory env `tactic s" in source
    # Tactics that do not parse (no Mathlib) are dropped; the core ones stay.
    assert "filterMap" in source
    for tactic in ("omega", "simp_all", "decide"):
        assert f'"(intros; {tactic})"' in source
    assert "(tactic|" not in source


def test_probe_treats_a_conclusion_false_on_its_own_as_an_impossibility_result():
    source = _build_hypothesis_probe_source("theorem t (h : 1 = 2) : False := by omega\n", "t", MARKER)
    assert "mkNot body" in source
    assert 'return "not_applicable"' in source


def test_user_text_saying_error_does_not_hide_a_completed_check():
    output = "\n".join(
        [
            "info: user printed error: nothing wrong",
            f"{MARKER} BEGIN",
            f"{MARKER} RESULT contradictory",
            f"{MARKER} END",
        ]
    )
    assert _parse_hypothesis_probe_output(0, output, MARKER).status == "contradictory"


def test_a_lean_error_diagnostic_still_means_unavailable():
    output = "\n".join(
        [
            "MOTOHypothesisProbe_x.lean:12:4: error: unknown identifier",
            f"{MARKER} BEGIN",
            f"{MARKER} END",
        ]
    )
    assert _parse_hypothesis_probe_output(0, output, MARKER).status == "unavailable"


# Prompts exempt impossibility results from the conditional checks.

IMPOSSIBILITY_EXEMPTION = "the premises it refutes are its subject"


def test_prompts_exempt_impossibility_results():
    discovery = build_proof_identification_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="b", source_content="c"
    )
    validator = build_proof_candidate_list_validation_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="b", source_title="", candidates_json="[]"
    )
    novelty = build_proof_novelty_prompt("P.", "T.", "theorem t : True := trivial", "")
    for prompt in (discovery, validator, novelty):
        assert IMPOSSIBILITY_EXEMPTION in prompt


def test_brainstorm_lean_route_warns_about_empty_conditionals():
    from backend.aggregator.prompts.submitter_prompts import get_submitter_system_prompt

    with_lean = get_submitter_system_prompt(lean4_enabled=True)
    assert "A conditional theorem" in with_lean
    assert "rated not novel" in with_lean
    assert IMPOSSIBILITY_EXEMPTION in with_lean
    assert "submit the unconditional version instead" in with_lean
    assert "A conditional theorem" not in get_submitter_system_prompt(lean4_enabled=False)


def test_discovery_prompts_prefer_the_unconditional_version():
    from backend.compiler.prompts.rigor_prompts import _DISCOVERY_SYSTEM_PROMPT

    discovery = build_proof_identification_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="b", source_content="c"
    )
    assert "propose the unconditional version instead" in discovery
    assert "choose the unconditional target instead" in _DISCOVERY_SYSTEM_PROMPT
    assert IMPOSSIBILITY_EXEMPTION in _DISCOVERY_SYSTEM_PROMPT
