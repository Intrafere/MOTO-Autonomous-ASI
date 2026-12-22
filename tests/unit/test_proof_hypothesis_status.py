"""Hypothesis status of Lean-verified theorems: parsing, rating, prompts, REST.

A verified "if H then result" theorem can have impossible hypotheses or ones
confined to an already-solved case. The novelty review reports a separate
hypothesis status; a collapsed status (or a Lean-proved contradiction) rates
the proof ``not_novel`` without ever failing the main novelty reply.
"""
from __future__ import annotations

import json

import pytest

from backend.api.routes import proofs as proofs_route
from backend.autonomous.core import proof_novelty as novelty_module
from backend.autonomous.core.proof_novelty import (
    COLLAPSED_HYPOTHESIS_STATUSES,
    VALID_HYPOTHESIS_STATUSES,
    ProofNoveltyAssessment,
    _parse_hypothesis_extension,
    _parse_novelty_payload,
    apply_hypothesis_status,
)
from backend.autonomous.prompts.proof_prompts import (
    PROOF_IDENTIFICATION_THEOREM_SCHEMA,
    PROOF_NOVELTY_RESPONSE_SCHEMA,
    build_proof_candidate_list_validation_prompt,
    build_proof_identification_prompt,
    build_proof_novelty_prompt,
    build_proof_statement_alignment_prompt,
    format_failure_hints_for_injection,
)
from backend.compiler.prompts import rigor_prompts
from backend.shared.models import FailedProofCandidate, ProofRecord


def _payload(**extension) -> str:
    data = {
        "novelty_tier": "mathematical_discovery",
        "reasoning": "A new bound.",
        "novelty_scope": "standalone",
        "group_claim": "",
        "group_proof_ids": [],
    }
    data.update(extension)
    return json.dumps(data)


# --- (1) parsing the optional extension -------------------------------------


@pytest.mark.parametrize("status", sorted(VALID_HYPOTHESIS_STATUSES))
def test_every_valid_status_with_a_reason_is_kept(status):
    assert _parse_hypothesis_extension(
        {"hypothesis_status": status, "hypothesis_status_reason": "Forces n = 2, which is solved."}
    ) == (status, "Forces n = 2, which is solved.")


@pytest.mark.parametrize("status", ["unconditional", "shown_live", "unverified"])
def test_non_collapse_status_needs_no_reason(status):
    assert _parse_hypothesis_extension({"hypothesis_status": status}) == (status, "")


def test_status_is_case_and_whitespace_insensitive():
    assert _parse_hypothesis_extension({"hypothesis_status": "  Shown_Live "}) == ("shown_live", "")


def test_missing_status_is_unclassified():
    assert _parse_hypothesis_extension({}) == ("unclassified", "")
    assert _parse_hypothesis_extension({"hypothesis_status": None}) == ("unclassified", "")


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize("bad", ["vacuous", "unclassified", "", 7, ["contradictory"], {"x": 1}])
def test_invalid_status_is_unclassified_and_drops_the_reason(bad):
    assert _parse_hypothesis_extension(
        {"hypothesis_status": bad, "hypothesis_status_reason": "some reason"}
    ) == ("unclassified", "")


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize("status", sorted(COLLAPSED_HYPOTHESIS_STATUSES))
def test_collapse_claim_without_a_reason_becomes_unverified(status):
    assert _parse_hypothesis_extension({"hypothesis_status": status}) == ("unverified", "")
    assert _parse_hypothesis_extension(
        {"hypothesis_status": status, "hypothesis_status_reason": "   \n\t "}
    ) == ("unverified", "")


def test_reason_is_whitespace_collapsed_and_bounded():
    status, reason = _parse_hypothesis_extension(
        {"hypothesis_status": "contradictory", "hypothesis_status_reason": "a  b\n\nc " + "x" * 5000}
    )
    assert status == "contradictory"
    assert reason.startswith("a b c ")
    assert len(reason) == novelty_module._HYPOTHESIS_REASON_LIMIT


def test_payload_carries_the_hypothesis_status():
    assessment = _parse_novelty_payload(
        _payload(hypothesis_status="unverified", hypothesis_status_reason="Not shown.")
    )
    assert assessment.novelty_tier == "mathematical_discovery"
    assert (assessment.hypothesis_status, assessment.hypothesis_status_reason) == (
        "unverified",
        "Not shown.",
    )


@pytest.mark.parametrize(
    "extension",
    [
        {},
        {"hypothesis_status": "nonsense"},
        {"hypothesis_status": 3, "hypothesis_status_reason": {"bad": True}},
        {"hypothesis_status": "contradictory"},
        {"hypothesis_status_reason": "reason without status"},
    ],
)
@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
def test_bad_extension_never_fails_the_main_reply(extension):
    assessment = _parse_novelty_payload(_payload(**extension), repairs=[])
    assert assessment.novelty_tier == "mathematical_discovery"
    assert assessment.reasoning == "A new bound."
    assert assessment.hypothesis_status in {"unclassified", "unverified"}


def test_parser_does_not_apply_the_rating_rule_itself():
    # The tier change is apply_hypothesis_status's job, run after parsing.
    assessment = _parse_novelty_payload(
        _payload(hypothesis_status="contradictory", hypothesis_status_reason="x>0 and x<0.")
    )
    assert assessment.novelty_tier == "mathematical_discovery"
    assert assessment.hypothesis_status == "contradictory"


# --- (2) apply_hypothesis_status --------------------------------------------


def _group_assessment(**overrides) -> ProofNoveltyAssessment:
    base = dict(
        novelty_tier="mathematical_discovery",
        reasoning="Strong result.",
        novelty_scope="group",
        group_claim="Together they cover every case.",
        group_proof_ids=("proof_001", "proof_002"),
    )
    base.update(overrides)
    return ProofNoveltyAssessment(**base)


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize("status", sorted(COLLAPSED_HYPOTHESIS_STATUSES))
def test_collapsed_status_rates_not_novel_standalone(status):
    result = apply_hypothesis_status(
        _group_assessment(hypothesis_status=status, hypothesis_status_reason="Forces n = 1.")
    )
    assert result.novelty_tier == "not_novel"
    assert result.novelty_scope == "standalone"
    assert result.group_claim == ""
    assert result.group_proof_ids == ()
    assert result.reasoning.startswith("Strong result. Rated not_novel because")
    assert "Forces n = 1." in result.reasoning
    assert result.hypothesis_status == status
    assert result.hypothesis_probe == ""


def test_collapsed_note_names_the_failure_kind():
    contradictory = apply_hypothesis_status(
        _group_assessment(hypothesis_status="contradictory", hypothesis_status_reason="r")
    )
    solved = apply_hypothesis_status(
        _group_assessment(hypothesis_status="reduces_to_solved", hypothesis_status_reason="r")
    )
    assert "contradict each other" in contradictory.reasoning
    assert "already-solved case" in solved.reasoning


def test_collapsed_note_is_not_added_twice_when_already_not_novel_standalone():
    assessment = ProofNoveltyAssessment(
        novelty_tier="not_novel",
        reasoning="Already rated.",
        hypothesis_status="contradictory",
        hypothesis_status_reason="r",
    )
    assert apply_hypothesis_status(assessment).reasoning == "Already rated."


def test_collapsed_note_stands_alone_without_prior_reasoning():
    result = apply_hypothesis_status(
        ProofNoveltyAssessment(
            novelty_tier="novel_variant",
            reasoning="",
            hypothesis_status="reduces_to_solved",
            hypothesis_status_reason="Only n <= 3.",
        )
    )
    assert result.reasoning.startswith("Rated not_novel because")


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize("status", ["unverified", "shown_live", "unconditional", "unclassified", ""])
def test_non_collapsed_status_keeps_the_rating(status):
    original = _group_assessment(hypothesis_status=status)
    result = apply_hypothesis_status(original, hypothesis_probe="not_shown")
    assert result.novelty_tier == original.novelty_tier
    assert result.novelty_scope == "group"
    assert result.group_proof_ids == original.group_proof_ids
    assert result.reasoning == original.reasoning
    assert result.hypothesis_probe == "not_shown"


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
def test_lean_contradiction_overrides_a_model_unconditional():
    result = apply_hypothesis_status(
        _group_assessment(hypothesis_status="unconditional"),
        hypothesis_probe="contradictory",
        probed_theorem_name="main_bound",
    )
    assert result.novelty_tier == "not_novel"
    assert result.novelty_scope == "standalone"
    assert result.hypothesis_status == "contradictory"
    assert result.hypothesis_probe == "contradictory"
    assert result.hypothesis_status_reason == (
        "Lean 4 proved that the hypotheses of `main_bound` contradict each other."
    )


def test_lean_contradiction_keeps_the_model_reason_after_the_lean_reason():
    result = apply_hypothesis_status(
        _group_assessment(hypothesis_status="contradictory", hypothesis_status_reason="x>0, x<0."),
        hypothesis_probe="contradictory",
    )
    assert result.hypothesis_status_reason == (
        "Lean 4 proved that the hypotheses of the main theorem contradict each other. x>0, x<0."
    )


def test_lean_contradiction_overrides_the_conservative_fallback():
    fallback = ProofNoveltyAssessment(
        novelty_tier="not_novel",
        reasoning="Fallback.",
        assessment_origin="conservative_fallback",
    )
    result = apply_hypothesis_status(fallback, hypothesis_probe="contradictory")
    assert result.novelty_tier == "not_novel"
    assert result.hypothesis_status == "contradictory"
    assert result.hypothesis_probe == "contradictory"
    assert result.assessment_origin == "conservative_fallback"


# --- (3) assess_proof_novelty_details end to end ----------------------------


class _FakeApi:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    async def generate_completion(self, **kwargs):
        self.calls.append(kwargs)
        content = self.contents[min(len(self.calls), len(self.contents)) - 1]
        return {"choices": [{"message": {"content": content}}]}


async def _assess(monkeypatch, contents, **kwargs):
    api = _FakeApi(contents)
    monkeypatch.setattr(novelty_module, "api_client_manager", api)
    assessment = await novelty_module.assess_proof_novelty_details(
        user_prompt="Solve the open problem.",
        theorem_statement="If H then the bound holds.",
        lean_code="theorem main_bound (n : Nat) (h : n > 5) : n > 4 := by omega",
        validator_model="validator",
        validator_context=16000,
        validator_max_tokens=1000,
        existing_novel_proofs="",
        task_id="proof_novelty_hyp",
        **kwargs,
    )
    return assessment, api


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.asyncio
async def test_details_collapse_rates_not_novel(monkeypatch):
    assessment, api = await _assess(
        monkeypatch,
        [_payload(hypothesis_status="reduces_to_solved", hypothesis_status_reason="Forces n<=3.")],
    )
    assert assessment.novelty_tier == "not_novel"
    assert assessment.hypothesis_status == "reduces_to_solved"
    assert len(api.calls) == 1


@pytest.mark.asyncio
async def test_details_unverified_keeps_the_tier(monkeypatch):
    assessment, _ = await _assess(monkeypatch, [_payload(hypothesis_status="unverified")])
    assert assessment.novelty_tier == "mathematical_discovery"
    assert assessment.hypothesis_status == "unverified"


@pytest.mark.asyncio
async def test_details_shows_the_lean_probe_note_in_the_prompt(monkeypatch):
    assessment, api = await _assess(
        monkeypatch,
        [_payload(hypothesis_status="unconditional")],
        hypothesis_probe="contradictory",
        probed_theorem_name="main_bound",
    )
    prompt = api.calls[0]["messages"][0]["content"]
    assert "Lean 4 proved that the hypotheses of `main_bound` contradict each other." in prompt
    assert 'Set hypothesis_status to "contradictory".' in prompt
    assert assessment.novelty_tier == "not_novel"
    assert assessment.hypothesis_status == "contradictory"
    assert assessment.hypothesis_probe == "contradictory"


@pytest.mark.asyncio
async def test_details_not_shown_probe_note_says_nothing_about_liveness(monkeypatch):
    _, api = await _assess(
        monkeypatch,
        [_payload(hypothesis_status="unverified")],
        hypothesis_probe="not_shown",
        probed_theorem_name="main_bound",
    )
    prompt = api.calls[0]["messages"][0]["content"]
    assert "could not show that the hypotheses of `main_bound` contradict" in prompt
    assert "does not show that the hypotheses can hold" in prompt


@pytest.mark.asyncio
async def test_details_conservative_fallback_still_honours_a_lean_contradiction(monkeypatch):
    assessment, api = await _assess(
        monkeypatch,
        ['{"novelty_tier":', "not json either"],
        hypothesis_probe="contradictory",
    )
    assert len(api.calls) == 2
    assert assessment.assessment_origin == "conservative_fallback"
    assert assessment.novelty_tier == "not_novel"
    assert assessment.hypothesis_status == "contradictory"


@pytest.mark.asyncio
async def test_details_retry_reply_carries_the_hypothesis_status(monkeypatch):
    assessment, api = await _assess(
        monkeypatch,
        ['{"novelty_tier":', _payload(hypothesis_status="contradictory", hypothesis_status_reason="r")],
    )
    assert len(api.calls) == 2
    retry_text = api.calls[1]["messages"][-1]["content"]
    assert '"hypothesis_status"' in retry_text
    assert assessment.novelty_tier == "not_novel"
    assert assessment.hypothesis_status == "contradictory"


NOVELTY_TIERS = {
    "not_novel", "novel_formulation", "novel_variant",
    "mathematical_discovery", "major_mathematical_discovery",
}


# --- (7) prompt builders ----------------------------------------------------


def test_novelty_prompt_has_the_hypothesis_status_section():
    prompt = build_proof_novelty_prompt(
        user_prompt="P.", theorem_statement="T.", lean_code="theorem t : True := trivial",
        existing_novel_proofs="",
    )
    assert "HYPOTHESIS STATUS (choose exactly one, separately from the tier):" in prompt
    assert "LEAN HYPOTHESIS CHECK:" in prompt
    assert "No automatic Lean 4 hypothesis check was run." in prompt
    for status in ("unconditional", "shown_live", "unverified", "reduces_to_solved", "contradictory"):
        assert f'"{status}"' in prompt


def test_novelty_prompt_rates_new_mathematics_rather_than_effort():
    prompt = build_proof_novelty_prompt(
        user_prompt="P.", theorem_statement="T.", lean_code="theorem t : True := trivial",
        existing_novel_proofs="",
    )
    assert "choose the lower one unless" in prompt
    assert "not how much work it took" in prompt
    # Effort alone cannot lift a proof past novel_formulation, but can still earn it.
    assert "never raise a tier above \"novel_formulation\"" in prompt
    assert "still earns it, even when the underlying result is known" in prompt
    assert "name the closest known theorem" in prompt
    assert "supplies the hard step" in prompt
    assert "Err toward" not in prompt
    # The example must not suggest a tier, and a copied example is not a valid one.
    assert _example_json(prompt)["novelty_tier"] not in NOVELTY_TIERS


def test_novelty_prompt_not_applicable_probe_note():
    prompt = build_proof_novelty_prompt(
        user_prompt="P.", theorem_statement="T.", lean_code="theorem t : True := trivial",
        existing_novel_proofs="", hypothesis_probe="not_applicable", probed_theorem_name="t",
    )
    assert "found no hypotheses to test in `t`" in prompt


def _example_json(prompt: str) -> dict:
    block = prompt.rsplit("JSON format:\n", 1)[1]
    parsed, _end = json.JSONDecoder().raw_decode(block.strip())
    return parsed


def test_novelty_example_ends_with_the_hypothesis_keys_in_schema_order():
    prompt = build_proof_novelty_prompt(
        user_prompt="P.", theorem_statement="T.", lean_code="theorem t : True := trivial",
        existing_novel_proofs="",
    )
    example = _example_json(prompt)
    assert list(example) == [spec.name for spec in PROOF_NOVELTY_RESPONSE_SCHEMA.keys]
    assert list(example)[-2:] == ["hypothesis_status", "hypothesis_status_reason"]
    assert example["hypothesis_status"] in VALID_HYPOTHESIS_STATUSES


def test_identification_prompt_asks_for_hypothesis_liveness():
    prompt = build_proof_identification_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="topic_1", source_content="C.",
    )
    assert "CONDITIONAL CANDIDATES:" in prompt
    item = _example_json(prompt)["theorems"][0]
    assert "hypothesis_liveness_rationale" in item
    declared = [spec.name for spec in PROOF_IDENTIFICATION_THEOREM_SCHEMA.keys]
    assert list(item) == [name for name in declared if name in item]


def test_candidate_list_prompt_checks_conditional_entries_and_master_hypotheses():
    with_master = build_proof_candidate_list_validation_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="t", source_title="",
        candidates_json="[]", allow_master_proofs=True,
    )
    without_master = build_proof_candidate_list_validation_prompt(
        user_prompt="P.", source_type="brainstorm", source_id="t", source_title="",
        candidates_json="[]", allow_master_proofs=False,
    )
    for prompt in (with_master, without_master):
        assert "Also check every conditional entry" in prompt
        assert "hypothesis_liveness_rationale gives no credible reason" in prompt
    assert "apply the conditional-entry check above to the master theorem" in with_master
    assert "apply the conditional-entry check above" not in without_master


def test_open_target_hint_no_longer_invites_stronger_assumptions():
    hint = FailedProofCandidate(
        source_brainstorm_id="topic_1", theorem_id="thm_1", theorem_statement="S.",
    )
    text = format_failure_hints_for_injection([hint])
    assert "stronger assumptions" not in text
    assert "Never add assumptions that contradict each other" in text


def test_statement_alignment_flags_added_hypotheses_as_weakened():
    prompt = build_proof_statement_alignment_prompt(
        user_prompt="P.", theorem_statement="T.", formal_sketch="", lean_code="theorem t : True := trivial",
        source_excerpt="",
    )
    assert "A hypothesis in the Lean theorem that the intended candidate does not state" in prompt
    assert "`relationship_to_candidate` to `weakened`" in prompt
    assert "standing assumptions do not already imply" in prompt


def test_rigor_discovery_has_the_conditional_target_guard():
    assert "A conditional target" in rigor_prompts._DISCOVERY_SYSTEM_PROMPT
    assert "if they contradict each other or reduce it to a solved case, decline" in (
        rigor_prompts._DISCOVERY_SYSTEM_PROMPT
    )


# --- (8) REST normalization -------------------------------------------------


def _record(**overrides) -> ProofRecord:
    base = dict(
        proof_id="proof_1",
        theorem_statement="T.",
        source_type="brainstorm",
        source_id="topic_1",
        lean_code="theorem t : True := trivial",
        novel=False,
        novelty_tier="not_novel",
    )
    base.update(overrides)
    return ProofRecord(**base)


def test_rest_normalization_keeps_valid_hypothesis_fields():
    payload = proofs_route._normalize_proof_response_provenance(
        _record(
            hypothesis_status="reduces_to_solved",
            hypothesis_status_reason="Forces n = 2.",
            hypothesis_probe="not_shown",
        )
    )
    assert payload["hypothesis_status"] == "reduces_to_solved"
    assert payload["hypothesis_status_reason"] == "Forces n = 2."
    assert payload["hypothesis_probe"] == "not_shown"


def test_rest_normalization_keeps_unclassified():
    payload = proofs_route._normalize_proof_response_provenance(
        {"proof_id": "p", "hypothesis_status": "unclassified"}
    )
    assert payload["hypothesis_status"] == "unclassified"


def test_rest_normalization_blanks_invalid_values_and_orphan_reasons():
    payload = proofs_route._normalize_proof_response_provenance(
        {
            "proof_id": "p",
            "hypothesis_status": "vacuous",
            "hypothesis_status_reason": "stale reason",
            "hypothesis_probe": "maybe",
        }
    )
    assert payload["hypothesis_status"] == ""
    assert payload["hypothesis_status_reason"] == ""
    assert payload["hypothesis_probe"] == ""


def test_rest_normalization_defaults_legacy_records():
    payload = proofs_route._normalize_proof_response_provenance({"proof_id": "legacy"})
    assert (
        payload["hypothesis_status"],
        payload["hypothesis_status_reason"],
        payload["hypothesis_probe"],
    ) == ("", "", "")
