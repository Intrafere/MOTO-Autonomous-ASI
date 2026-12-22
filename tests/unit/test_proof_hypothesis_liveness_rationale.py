"""Discovery's hypothesis liveness rationale reaches the pre-Lean list Validator."""
from __future__ import annotations

import json

import pytest

from backend.autonomous.agents import proof_candidate_list_validator as list_validator_module
from backend.autonomous.agents import proof_identification_agent as identification_module
from backend.autonomous.agents.proof_candidate_list_validator import ProofCandidateListValidator
from backend.autonomous.agents.proof_identification_agent import ProofIdentificationAgent
from backend.shared.api_client_manager import api_client_manager
from backend.shared.config import system_config
from backend.shared.models import FailedProofCandidate, ProofCandidate

LIVENESS = "H holds for every prime p > 7, where the problem is still open."


def _theorem(theorem_id: str, **overrides) -> dict:
    item = {
        "theorem_id": theorem_id,
        "statement": f"If H then the bound for {theorem_id}.",
        "formal_sketch": "Induct on n.",
        "expected_novelty_tier": "mathematical_discovery",
        "prompt_relevance_rationale": "Directly advances the prompt.",
        "novelty_rationale": "Not in Mathlib or standard references.",
        "why_not_standard_known_result": "No textbook states this bound.",
        "retry_open_target_id": "",
    }
    item.update(overrides)
    return item


class _ScriptedApi:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    async def prewarm_assistant_memory_context(self, **_kwargs):
        return ""

    async def generate_completion(self, **kwargs):
        self.calls.append(kwargs)
        content = self.contents[min(len(self.calls), len(self.contents)) - 1]
        return {"choices": [{"message": {"content": content}}]}


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    async def capture(_event_type, _payload):
        return None

    monkeypatch.setattr(api_client_manager, "_broadcast", capture)
    monkeypatch.setattr(system_config, "proof_single_shot_enabled", True, raising=False)
    monkeypatch.setattr(system_config, "proof_master_proofs_enabled", True, raising=False)


def test_parser_reads_and_strips_the_liveness_rationale():
    payload = json.dumps(
        {
            "has_provable_theorems": True,
            "theorems": [
                _theorem("cond", hypothesis_liveness_rationale=f"  {LIVENESS}  "),
                _theorem("plain"),
                _theorem("nulled", hypothesis_liveness_rationale=None),
            ],
        }
    )
    has_candidates, candidates = ProofIdentificationAgent._parse_candidate_payload(payload)
    assert has_candidates is True
    by_id = {candidate.theorem_id: candidate for candidate in candidates}
    assert by_id["cond"].hypothesis_liveness_rationale == LIVENESS
    assert by_id["plain"].hypothesis_liveness_rationale == ""
    assert by_id["nulled"].hypothesis_liveness_rationale == ""


def test_liveness_rationale_is_optional_and_never_an_unknown_key():
    payload = json.dumps({"has_provable_theorems": True, "theorems": [_theorem("plain")]})
    _, candidates = ProofIdentificationAgent._parse_candidate_payload(payload, repairs=[])
    assert len(candidates) == 1
    assert "hypothesis_liveness_rationale" in identification_module._THEOREM_KNOWN_KEYS


def test_mislabeled_liveness_rationale_is_recovered():
    # The misspelled key sits in the schema slot of the key it stands for.
    item = _theorem("cond")
    retry = item.pop("retry_open_target_id")
    item["hypothesis_liveness_rationle"] = LIVENESS
    item["retry_open_target_id"] = retry
    repairs: list = []
    _, candidates = ProofIdentificationAgent._parse_candidate_payload(
        json.dumps({"has_provable_theorems": True, "theorems": [item]}), repairs=repairs
    )
    assert candidates[0].hypothesis_liveness_rationale == LIVENESS
    assert any(getattr(r, "to_key", "") == "hypothesis_liveness_rationale" for r in repairs)


@pytest.mark.asyncio
async def test_identified_rationale_reaches_the_candidate_list_validator(monkeypatch):
    identify_api = _ScriptedApi(
        [
            json.dumps(
                {
                    "has_provable_theorems": True,
                    "theorems": [_theorem("cond", hypothesis_liveness_rationale=LIVENESS)],
                }
            )
        ]
    )
    monkeypatch.setattr(identification_module, "api_client_manager", identify_api)
    agent = ProofIdentificationAgent(
        model_id="m", context_window=32000, max_output_tokens=2000, role_id="ident_test"
    )
    _, candidates = await agent.identify_candidates(
        user_research_prompt="Bound the sequence.",
        source_type="brainstorm",
        source_id="topic_1",
        source_content="Source content.",
    )
    assert candidates[0].hypothesis_liveness_rationale == LIVENESS

    validator_api = _ScriptedApi(
        [
            json.dumps(
                {
                    "results": [
                        {"theorem_id": "cond", "decision": "approve_novel", "reasoning": "Live."}
                    ],
                    "feedback": "Fine.",
                }
            )
        ]
    )
    monkeypatch.setattr(list_validator_module, "api_client_manager", validator_api)
    validator = ProofCandidateListValidator(
        model_id="v", context_window=32000, max_output_tokens=2000, role_id="list_val_test"
    )
    validation = await validator.validate(
        user_prompt="Bound the sequence.",
        source_type="brainstorm",
        source_id="topic_1",
        source_title="",
        candidates=candidates,
    )
    assert [r.decision for r in validation.results] == ["approve_novel"]
    prompt = validator_api.calls[0]["messages"][0]["content"]
    assert f'"hypothesis_liveness_rationale":"{LIVENESS}"' in prompt
    assert "Also check every conditional entry" in prompt


def test_failed_candidate_keeps_the_liveness_rationale():
    candidate = ProofCandidate(
        theorem_id="cond", statement="If H then B.", hypothesis_liveness_rationale=LIVENESS
    )
    dumped = candidate.model_dump(mode="json")
    assert dumped["hypothesis_liveness_rationale"] == LIVENESS
    failed = FailedProofCandidate(
        source_brainstorm_id="topic_1",
        theorem_id="cond",
        theorem_statement="If H then B.",
        hypothesis_liveness_rationale=LIVENESS,
    )
    assert failed.model_dump(mode="json")["hypothesis_liveness_rationale"] == LIVENESS
