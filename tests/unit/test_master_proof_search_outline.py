"""Verified proofs reach models as outlines they can expand.

Covers the search index metadata, Assistant memory packs (code loading, outline
rendering, expansion offers), the verified proofs list, and the
`search_lean_proofs` tool. Master proofs are outlined as their solved template;
long individual proofs are outlined too, while short ones stay whole.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared.master_proof_context import (
    PROOF_OUTLINE_CLOSED_NOTICE,
    PROOF_OUTLINE_NOTICE,
    apply_expansion_result,
    build_solved_template,
    entry_end_marker,
    inline_full_proofs,
    lookup_proof,
    master_proof_search_metadata,
    offered_handles,
    outline_start_line,
    proof_handle,
    register_proof,
    withdraw_expansion_offers,
)
from backend.shared.master_proof_expansion import (
    ExpansionCall,
    offers_proof_expansion,
    resolve_proof_expansions,
)
from backend.shared.models import MasterProofStep, MasterProofSummary, ProofRecord
from backend.shared.proof_search.assistant_coordinator import AssistantProofSearchCoordinator
from backend.shared.proof_search.assistant_models import AssistantProofPack, AssistantProofSupport
from backend.shared.proof_search.models import ProofSearchResponse, UnifiedProofSearchRecord
from backend.shared.proof_search.moto_sources import normalize_proof_record
from backend.shared.proof_search.syntheticlib4_sources import normalize_syntheticlib4_record
from backend.shared.proof_search.tool_adapter import execute_search_lean_proofs

MASTER_CODE = """import Mathlib

def weight (n : Nat) : Nat := n + 1

lemma helper (n : Nat) : n = n := by
  rfl

lemma step_one (n : Nat) : n + 0 = n := by
  have h : n + 0 = n := by
    simp
  exact h

lemma step_two (n : Nat) : 0 + n = n := by
  have h : 0 + n = n := by
    simp
  exact h

theorem master (n : Nat) : n + 0 = n ∧ 0 + n = n := by
  exact ⟨step_one n, step_two n⟩
"""
SUMMARY = MasterProofSummary(
    root_theorem_name="master",
    steps=[MasterProofStep(name="step_one"), MasterProofStep(name="step_two")],
)
STATEMENT = "theorem master (n : Nat) : n + 0 = n ∧ 0 + n = n"
# Prompts register the stripped Lean file, so its handle is the stripped file's.
HANDLE = proof_handle(MASTER_CODE.strip())
SOLVED_STEP_ONE = (
    "-- solved step\n"
    "lemma step_one (n : Nat) : n + 0 = n := by\n"
    "  have h : n + 0 = n := by sorry  -- hidden\n"
    "  exact h"
)
STEP_TWO_TEXT = "lemma step_two (n : Nat) : 0 + n = n := by\n  have h : 0 + n = n := by\n    simp\n  exact h"


def _long_individual_code(count: int = 8) -> str:
    """A verified-style Lean file far longer than 1200 characters, main theorem last."""
    parts = ["import Mathlib", ""]
    for index in range(count):
        parts.append(
            f"lemma shift_le_{index} (a b : Nat) (h : a ≤ b) : a + {index} ≤ b + {index} := by\n"
            f"  have h1 : a + {index} ≤ b + {index} := by\n"
            "    apply Nat.add_le_add_right\n"
            "    exact h\n"
            f"  have h2 : a ≤ b + {index} := by\n"
            f"    exact Nat.le_trans h (Nat.le_add_right b {index})\n"
            "  exact h1\n"
        )
    parts.append(
        "theorem shift_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1 := by\n"
        "  have key : a + 1 ≤ b + 1 := by\n"
        "    exact shift_le_1 a b h\n"
        "  exact key\n"
    )
    return "\n".join(parts)


LONG_CODE = _long_individual_code()
LONG_STATEMENT = "theorem shift_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1"
LONG_HANDLE = proof_handle(LONG_CODE.strip())
LONG_MAIN_OUTLINE = (
    "theorem shift_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1 := by\n"
    "  have key : a + 1 ≤ b + 1 := by sorry  -- hidden\n"
    "  exact key"
)

# Individual proofs whose outlines would hide some code but save too little of it
# (under 300 characters, or under 20% of the file), so they are shown whole.
_SMALL_NESTED = "\n".join(f"    have s{index} : a + {index} = {index} + a := by omega" for index in range(5))
SMALL_SAVING_CODE = (
    "lemma small_fact (a : Nat) : a + 0 = 0 + a := by\n"
    "  have key : a + 0 = 0 + a := by\n" + _SMALL_NESTED + "\n    omega\n  exact key"
)
_FLAT_LEMMAS = "\n\n".join(
    f"lemma flat_{index} (a : Nat) : a + {index} = {index} + a := by\n  omega" for index in range(60)
)
_BIG_NESTED = "\n".join(f"    have s{index} : a + {index} = {index} + a := by omega" for index in range(12))
LOW_RATIO_CODE = (
    f"import Mathlib\n\n{_FLAT_LEMMAS}\n\n"
    "theorem big_main (a : Nat) : a + 0 = 0 + a := by\n"
    "  have key : a + 0 = 0 + a := by\n" + _BIG_NESTED + "\n    omega\n  exact key"
)
# A master proof whose outline would hide nothing: every proof is one layer deep.
FLAT_MASTER_CODE = """import Mathlib

lemma step_one (n : Nat) : n + 0 = n := by
  simp

lemma step_two (n : Nat) : 0 + n = n := by
  simp

theorem master (n : Nat) : n + 0 = n ∧ 0 + n = n := by
  exact ⟨step_one n, step_two n⟩"""


def _individual_record_with(code: str, name: str) -> UnifiedProofSearchRecord:
    return UnifiedProofSearchRecord(
        search_id=f"moto:{name}",
        corpus="moto",
        corpus_scope="history",
        proof_id=f"{name}_id",
        theorem_name=name,
        theorem_statement=f"theorem {name}",
        lean_code=code,
        lean_code_hash=f"{name}_code_hash",
        theorem_statement_hash=f"{name}_stmt_hash",
        verified=True,
        canonical_uri=f"moto-proof://moto/{name}",
    )


def _master_record(*, lean_code: str = MASTER_CODE, corpus: str = "syntheticlib4") -> UnifiedProofSearchRecord:
    return UnifiedProofSearchRecord(
        search_id=f"{corpus}:master",
        corpus=corpus,
        corpus_scope="stable",
        proof_id="master_fp",
        external_fingerprint="master_fp",
        theorem_name="master",
        theorem_statement=STATEMENT,
        lean_code=lean_code,
        lean_code_hash="master_code_hash",
        theorem_statement_hash="master_stmt_hash",
        verified=True,
        canonical_uri=f"{corpus}://release_1/master_fp",
        metadata=master_proof_search_metadata("master_proof", SUMMARY),
    )


def _individual_record() -> UnifiedProofSearchRecord:
    return UnifiedProofSearchRecord(
        search_id="moto:helper",
        corpus="moto",
        corpus_scope="history",
        proof_id="helper_id",
        theorem_name="helper",
        theorem_statement="theorem helper : True",
        lean_code="theorem helper : True := by\n  trivial\n",
        lean_code_hash="helper_code_hash",
        theorem_statement_hash="helper_stmt_hash",
        verified=True,
        canonical_uri="moto-proof://moto/helper",
    )


def _long_individual_record() -> UnifiedProofSearchRecord:
    return UnifiedProofSearchRecord(
        search_id="moto:shift_main",
        corpus="moto",
        corpus_scope="history",
        proof_id="shift_main_id",
        theorem_name="shift_main",
        theorem_statement=LONG_STATEMENT,
        lean_code=LONG_CODE,
        lean_code_hash="shift_code_hash",
        theorem_statement_hash="shift_stmt_hash",
        verified=True,
        canonical_uri="moto-proof://moto/shift_main",
    )


def _pack(*supports: AssistantProofSupport) -> AssistantProofPack:
    return AssistantProofPack(
        workflow_mode="autonomous",
        target_kind="proof_candidate",
        target_hash="target",
        results=list(supports),
    )


class SearchMetadataTests(unittest.TestCase):
    def test_master_proofs_record_their_main_theorem_and_steps(self):
        self.assertEqual(
            master_proof_search_metadata("master_proof", SUMMARY),
            {
                "proof_kind": "master_proof",
                "master_proof_root_name": "master",
                "master_proof_step_names": ["step_one", "step_two"],
            },
        )
        self.assertEqual(
            master_proof_search_metadata("master_proof", SUMMARY.model_dump())["master_proof_step_names"],
            ["step_one", "step_two"],
        )
        self.assertEqual(master_proof_search_metadata("individual", SUMMARY), {})
        self.assertEqual(master_proof_search_metadata("", None), {})

    def test_moto_master_proof_records_carry_the_outline_metadata(self):
        proof = ProofRecord(
            proof_id="proof_master",
            theorem_statement=STATEMENT,
            theorem_name="master",
            source_type="brainstorm",
            source_id="topic_001",
            proof_kind="master_proof",
            master_proof=SUMMARY,
            lean_code=MASTER_CODE,
        )
        record = normalize_proof_record(proof)
        self.assertEqual(record.metadata["proof_kind"], "master_proof")
        self.assertEqual(record.metadata["master_proof_step_names"], ["step_one", "step_two"])

        individual = normalize_proof_record(proof.model_copy(update={"proof_kind": "individual"}))
        self.assertNotIn("proof_kind", individual.metadata)

    def test_syntheticlib4_records_that_declare_a_master_proof_carry_it(self):
        payload = {
            "fingerprint": "fp_master",
            "theorem_statement": STATEMENT,
            "lean_code": MASTER_CODE,
            "proof_kind": "master_proof",
            "master_proof": {"root_theorem_name": "master", "steps": [{"name": "step_one"}]},
        }
        record = normalize_syntheticlib4_record(payload, release_id="release_1")
        self.assertEqual(record.metadata["proof_kind"], "master_proof")
        self.assertEqual(record.metadata["master_proof_step_names"], ["step_one"])

        plain = normalize_syntheticlib4_record(
            {key: value for key, value in payload.items() if key not in {"proof_kind", "master_proof"}},
            release_id="release_1",
        )
        self.assertNotIn("proof_kind", plain.metadata)


class SolvedTemplateTests(unittest.TestCase):
    def test_a_master_proof_outline_labels_its_steps_and_hides_nested_proofs(self):
        template = build_solved_template(MASTER_CODE, SUMMARY)
        self.assertIn(SOLVED_STEP_ONE, template)
        self.assertIn("-- master theorem\ntheorem master (n : Nat)", template)
        self.assertNotIn("simp", template)
        self.assertNotIn("import Mathlib", template)

    def test_a_tight_budget_drops_helpers_before_the_main_theorem_or_steps(self):
        helpers = "\n".join(
            f"lemma aux_{index} (n : Nat) : n + {index} = {index} + n := by\n"
            f"  have h : n + {index} = {index} + n := by\n"
            "    omega\n"
            "  exact h\n"
            for index in range(30)
        )
        code = f"import Mathlib\n\n{helpers}\n{STEP_TWO_TEXT}\n\ntheorem root (n : Nat) : 0 + n = n := by\n  exact step_two n\n"
        summary = MasterProofSummary(root_theorem_name="root", steps=[MasterProofStep(name="step_two")])

        tight = build_solved_template(code, summary, budget_chars=600)
        self.assertIn("-- master theorem\ntheorem root (n : Nat) : 0 + n = n := by\n  exact step_two n", tight)
        self.assertIn("-- solved step\nlemma step_two", tight)
        self.assertNotIn("lemma aux_0 ", tight)
        not_listed = tight.splitlines()[-1]
        self.assertTrue(not_listed.startswith("-- Not listed: 0 definitions and "), not_listed)
        self.assertIn(f"({len(code)} characters of Lean 4 in total)", not_listed)

        unbounded = build_solved_template(code, summary, budget_chars=0)
        self.assertIn("lemma aux_0 (n : Nat)", unbounded)
        self.assertNotIn("Not listed", unbounded)


class AssistantPackRenderingTests(unittest.TestCase):
    def test_a_master_support_is_shown_as_its_outline_and_offered_for_expansion(self):
        support = AssistantProofSupport.from_record(_master_record())
        self.assertTrue(support.is_master_proof)

        text = _pack(support).to_memory_prompt_context()

        self.assertIn(PROOF_OUTLINE_NOTICE + "\n", text)
        self.assertIn(f"1. master (MASTER PROOF, id {HANDLE})", text)
        self.assertIn(outline_start_line(HANDLE) + "\n", text)
        self.assertIn(SOLVED_STEP_ONE, text)
        self.assertNotIn("Lean 4 Code:", text)
        self.assertIn(entry_end_marker(HANDLE), text)
        registered = lookup_proof(HANDLE)
        self.assertEqual(registered.lean_code, MASTER_CODE.strip())
        self.assertEqual(registered.proof_kind, "master_proof")
        self.assertTrue(offers_proof_expansion([{"role": "user", "content": text}]))

    def test_support_outline_matches_the_rendered_outline(self):
        text, is_outline = AssistantProofSupport.from_record(_master_record()).outline()
        self.assertTrue(is_outline)
        self.assertIn(SOLVED_STEP_ONE, text)

        short_text, short_is_outline = AssistantProofSupport.from_record(_individual_record()).outline()
        self.assertFalse(short_is_outline)
        self.assertEqual(short_text, "theorem helper : True := by\n  trivial")

    def test_a_listing_keeps_the_offer_but_not_the_outline(self):
        support = AssistantProofSupport.from_record(_master_record())
        text = _pack(support).to_memory_prompt_context(listing_only=True)
        self.assertIn(PROOF_OUTLINE_NOTICE, text)
        self.assertIn("Lean 4 code: hidden for the prompt budget.", text)
        self.assertIn(entry_end_marker(HANDLE), text)
        self.assertNotIn(outline_start_line(HANDLE), text)
        self.assertNotIn("lemma step_one", text)

    def test_retrieved_excerpts_follow_the_listing(self):
        support = AssistantProofSupport.from_record(_master_record())
        text = _pack(support).to_memory_prompt_context(
            listing_only=True, retrieved_excerpts="EXCERPT: lemma step_two uses simp"
        )
        self.assertIn("Most relevant excerpts:\nEXCERPT: lemma step_two uses simp", text)
        self.assertLess(text.index(entry_end_marker(HANDLE)), text.index("Most relevant excerpts"))

    def test_a_master_support_without_loaded_code_is_not_offered(self):
        support = AssistantProofSupport.from_record(_master_record(lean_code=""))
        text = _pack(support).to_memory_prompt_context()
        self.assertEqual(offered_handles(text), [])
        self.assertNotIn(PROOF_OUTLINE_NOTICE, text)
        self.assertIn("[metadata-only support", text)

    def test_short_individual_supports_keep_their_full_code(self):
        text = _pack(AssistantProofSupport.from_record(_individual_record())).to_memory_prompt_context()
        self.assertIn("Lean 4 Code:\ntheorem helper : True := by\n  trivial", text)
        self.assertNotIn(PROOF_OUTLINE_NOTICE, text)
        self.assertEqual(offered_handles(text), [])

    def test_long_individual_supports_are_outlined_and_never_cut(self):
        self.assertGreater(len(LONG_CODE), 1200)
        text = _pack(AssistantProofSupport.from_record(_long_individual_record())).to_memory_prompt_context()
        self.assertIn(PROOF_OUTLINE_NOTICE, text)
        self.assertIn(f"1. shift_main (id {LONG_HANDLE})", text)
        self.assertNotIn("MASTER PROOF", text)
        self.assertIn(LONG_MAIN_OUTLINE, text)
        self.assertIn("lemma shift_le_7 (a b : Nat)", text)
        self.assertNotIn("Nat.le_trans", text)
        self.assertEqual(offered_handles(text), [LONG_HANDLE])
        self.assertEqual(lookup_proof(LONG_HANDLE).proof_kind, "individual")

    def test_individual_proofs_whose_outline_saves_too_little_stay_whole(self):
        for code, name in ((SMALL_SAVING_CODE, "small_fact"), (LOW_RATIO_CODE, "big_main")):
            with self.subTest(name=name):
                support = AssistantProofSupport.from_record(_individual_record_with(code, name))
                text, is_outline = support.outline()
                self.assertFalse(is_outline)
                self.assertEqual(text, code.strip())
                rendered = _pack(support).to_memory_prompt_context()
                self.assertIn(f"Lean 4 Code:\n{code.strip()}", rendered)
                self.assertEqual(offered_handles(rendered), [])
                self.assertNotIn(PROOF_OUTLINE_NOTICE, rendered)

    def test_a_master_proof_whose_outline_hides_nothing_is_shown_whole(self):
        support = AssistantProofSupport.from_record(_master_record(lean_code=FLAT_MASTER_CODE))
        self.assertTrue(support.is_master_proof)
        text, is_outline = support.outline()
        self.assertFalse(is_outline)
        self.assertEqual(text, FLAT_MASTER_CODE)

        rendered = _pack(support).to_memory_prompt_context()
        self.assertIn("1. master\n", rendered)
        self.assertNotIn("MASTER PROOF, id", rendered)
        self.assertIn(f"Lean 4 Code:\n{FLAT_MASTER_CODE}", rendered)
        self.assertEqual(offered_handles(rendered), [])
        self.assertNotIn(PROOF_OUTLINE_NOTICE, rendered)

    def test_a_small_master_proof_that_hides_code_is_still_outlined(self):
        # Master proofs have no saving threshold: MASTER_CODE hides only a few lines.
        self.assertLess(len(MASTER_CODE) - len(build_solved_template(MASTER_CODE, SUMMARY)), 300)
        text, is_outline = AssistantProofSupport.from_record(_master_record()).outline()
        self.assertTrue(is_outline)
        self.assertIn(SOLVED_STEP_ONE, text)

    def test_metadata_only_rendering_shows_no_code_and_offers_nothing(self):
        pack = _pack(
            AssistantProofSupport.from_record(_master_record()),
            AssistantProofSupport.from_record(_long_individual_record()),
            AssistantProofSupport.from_record(_individual_record()),
        )
        text = pack.to_prompt_context(metadata_only=True)
        self.assertEqual(text.count("Lean code: [metadata-only support"), 3)
        self.assertEqual(offered_handles(text), [])
        self.assertNotIn(PROOF_OUTLINE_NOTICE, text)
        self.assertNotIn(PROOF_OUTLINE_CLOSED_NOTICE, text)
        self.assertNotIn("Outline of proof", text)
        self.assertNotIn("Lean 4 Code:", text)
        self.assertNotIn("id pf_", text)
        for fragment in ("lemma step_one", "shift_le_0", "trivial"):
            self.assertNotIn(fragment, text)
        self.assertIn(f"Statement: {STATEMENT}", text)
        self.assertIn(f"Statement: {LONG_STATEMENT}", text)

    def test_retrieval_source_text_holds_every_supports_full_code(self):
        pack = _pack(
            AssistantProofSupport.from_record(_long_individual_record()),
            AssistantProofSupport.from_record(_individual_record()),
            AssistantProofSupport.from_record(_master_record(lean_code="")),
        )
        source = pack.retrieval_source_text()
        self.assertIn(LONG_CODE.strip(), source)
        self.assertIn("theorem helper : True := by\n  trivial", source)
        self.assertNotIn("Lean 4 code of master", source)

    def test_saved_pack_metadata_never_contains_lean_code(self):
        support = AssistantProofSupport.from_record(_master_record())
        dumped = _pack(support).metadata_only_dump()["results"][0]
        self.assertEqual(dumped["lean_code"], "")
        self.assertEqual(dumped["proof_kind"], "master_proof")
        self.assertEqual(dumped["master_proof_step_names"], ["step_one", "step_two"])


class ExpansionOfferTests(unittest.TestCase):
    def test_a_proof_listed_twice_closes_everywhere_once_expanded(self):
        marker = entry_end_marker(HANDLE)
        prompt = f"{PROOF_OUTLINE_NOTICE}\nA\n{marker}\nB\n{PROOF_OUTLINE_NOTICE}\nC\n{marker}\n"
        expanded = apply_expansion_result(prompt, HANDLE, "RESULT")
        self.assertEqual(offered_handles(expanded), [])
        self.assertEqual(expanded.count("RESULT"), 1)
        kept = apply_expansion_result(prompt, HANDLE, "RESULT", keep_offer=True)
        self.assertEqual(kept.count(marker), 2)

    def test_withdrawing_offers_closes_every_notice_but_keeps_its_explanation(self):
        marker = entry_end_marker(HANDLE)
        prompt = f"{PROOF_OUTLINE_NOTICE}\nA\n{marker}\n{PROOF_OUTLINE_NOTICE}\nB\n"
        withdrawn = withdraw_expansion_offers(prompt)
        self.assertNotIn(PROOF_OUTLINE_NOTICE, withdrawn)
        # Hidden code is still explained, but no expansion is offered.
        self.assertEqual(withdrawn.count(PROOF_OUTLINE_CLOSED_NOTICE), 2)
        self.assertNotIn("expand_proof", withdrawn)
        self.assertIn("never an unproved part", PROOF_OUTLINE_CLOSED_NOTICE)
        self.assertLess(len(withdrawn), len(prompt))
        self.assertEqual(offered_handles(withdrawn), [])
        self.assertIn(f"[closed proof {HANDLE}]", withdrawn)

    def test_tool_calls_see_individual_proofs_whole_and_master_proofs_as_templates(self):
        prompt = _pack(
            AssistantProofSupport.from_record(_long_individual_record()),
            AssistantProofSupport.from_record(_master_record()),
        ).to_memory_prompt_context()
        self.assertEqual(offered_handles(prompt), [LONG_HANDLE, HANDLE])

        inlined = inline_full_proofs(prompt, lambda text: True)

        self.assertIn(f"Lean 4 Code:\n{LONG_CODE.strip()}\n[closed proof {LONG_HANDLE}]", inlined)
        self.assertIn(SOLVED_STEP_ONE, inlined)
        self.assertIn(f"[closed proof {HANDLE}]", inlined)
        self.assertEqual(offered_handles(inlined), [])
        self.assertNotIn(PROOF_OUTLINE_NOTICE, inlined)
        # The master template still hides code, so the explanation stays.
        self.assertIn(PROOF_OUTLINE_CLOSED_NOTICE, inlined)

        # Full code that does not fit stays an outline, still closed.
        kept = inline_full_proofs(prompt, lambda text: len(text) <= len(prompt))
        self.assertIn(LONG_MAIN_OUTLINE, kept)
        self.assertNotIn("Nat.le_trans", kept)
        self.assertEqual(offered_handles(kept), [])

    def test_a_proof_listed_twice_is_inlined_in_every_listing_or_in_none(self):
        support = AssistantProofSupport.from_record(_long_individual_record())
        prompt = (
            "PROOFS LIST\n" + _pack(support).to_prompt_context()
            + "\n\nMEMORY\n" + _pack(support).to_memory_prompt_context()
        )
        self.assertEqual(prompt.count(entry_end_marker(LONG_HANDLE)), 2)

        inlined = inline_full_proofs(prompt, lambda text: True)
        self.assertEqual(
            inlined.count(f"Lean 4 Code:\n{LONG_CODE.strip()}\n[closed proof {LONG_HANDLE}]"), 2
        )
        self.assertNotIn(outline_start_line(LONG_HANDLE), inlined)
        self.assertNotIn(LONG_MAIN_OUTLINE, inlined)
        self.assertEqual(offered_handles(inlined), [])

        # One character short of room for both full copies: neither listing is
        # inlined (one copy alone would fit), both stay outlines.
        both_minus_one = len(inlined) - 1
        self.assertGreater(both_minus_one - len(prompt), (len(inlined) - len(prompt)) // 2)
        kept = inline_full_proofs(prompt, lambda text: len(text) <= both_minus_one)
        self.assertEqual(kept.count(LONG_MAIN_OUTLINE), 2)
        self.assertNotIn("Nat.le_trans", kept)
        self.assertEqual(kept.count(f"[closed proof {LONG_HANDLE}]"), 2)
        self.assertEqual(offered_handles(kept), [])

    def test_code_listed_once_as_a_master_proof_keeps_its_master_kind(self):
        code = _long_individual_code(9).strip()
        handle = register_proof(
            proof_id="as_master",
            theorem_name="shift_main",
            theorem_statement=LONG_STATEMENT,
            lean_code=code,
            proof_kind="master_proof",
        )
        record = _long_individual_record().model_copy(
            update={"search_id": "moto:shift_nine", "proof_id": "as_individual", "lean_code": code}
        )
        rendered = _pack(AssistantProofSupport.from_record(record)).to_memory_prompt_context()
        self.assertEqual(offered_handles(rendered), [handle])

        registered = lookup_proof(handle)
        self.assertEqual(registered.proof_kind, "master_proof")
        self.assertEqual(registered.proof_id, "as_individual")
        # As a master proof it stays an outline when a tool call closes the offers.
        closed = inline_full_proofs(rendered, lambda text: True)
        self.assertNotIn("Nat.le_trans", closed)
        self.assertIn(f"[closed proof {handle}]", closed)


class AssistantExpansionFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_master_proof_in_assistant_memory_can_be_expanded(self):
        support = AssistantProofSupport.from_record(_master_record())
        prompt = "TASK\n\n" + _pack(support).to_memory_prompt_context()
        answers: list[str] = []
        reviews: list[list[dict]] = []

        async def generate(messages):
            answers.append(messages[0]["content"])
            return {"choices": [{"message": {"content": '{"submission": "final"}'}}]}

        async def generate_review(messages):
            reviews.append(messages)
            return {"choices": [{"message": {"content": '{"keep_declarations": ["step_two"]}'}}]}

        async def broadcast(event, payload):
            return None

        call = ExpansionCall(
            task_id="proof_form_001",
            role_id="autonomous_proof_formalization",
            model="model/x",
            messages=[{"role": "user", "content": prompt}],
            generate=generate,
            generate_review=generate_review,
            fits=lambda text: True,
            response_text=lambda response: response["choices"][0]["message"]["content"],
            broadcast=broadcast,
        )
        result = await resolve_proof_expansions(
            call,
            {"choices": [{"message": {"content": json.dumps({"expand_proof": HANDLE})}}]},
        )

        self.assertEqual(result["choices"][0]["message"]["content"], '{"submission": "final"}')
        self.assertIn("PROOF EXPANSION REVIEW", reviews[0][0]["content"])
        self.assertIn(MASTER_CODE.strip(), reviews[0][0]["content"])
        self.assertIn(STEP_TWO_TEXT, answers[0])
        self.assertEqual(offered_handles(answers[0]), [])

    async def test_a_long_individual_proof_in_assistant_memory_can_be_expanded(self):
        support = AssistantProofSupport.from_record(_long_individual_record())
        prompt = "TASK\n\n" + _pack(support).to_memory_prompt_context()
        answers: list[str] = []
        events: list[tuple[str, dict]] = []

        async def generate(messages):
            answers.append(messages[0]["content"])
            return {"choices": [{"message": {"content": '{"submission": "final"}'}}]}

        async def generate_review(messages):
            return {"choices": [{"message": {"content": '{"keep_declarations": ["shift_le_3"]}'}}]}

        async def broadcast(event, payload):
            events.append((event, payload))

        call = ExpansionCall(
            task_id="comp_writer_001",
            role_id="compiler_writer",
            model="model/x",
            messages=[{"role": "user", "content": prompt}],
            generate=generate,
            generate_review=generate_review,
            fits=lambda text: True,
            response_text=lambda response: response["choices"][0]["message"]["content"],
            broadcast=broadcast,
        )
        await resolve_proof_expansions(
            call,
            {"choices": [{"message": {"content": json.dumps({"expand_proof": LONG_HANDLE})}}]},
        )

        self.assertIn("Nat.le_trans h (Nat.le_add_right b 3)", answers[0])
        self.assertNotIn("Nat.le_add_right b 4", answers[0])
        self.assertEqual(offered_handles(answers[0]), [])
        payloads = [payload for event, payload in events if event == "master_proof_context_expanded"]
        self.assertTrue(payloads)
        self.assertEqual(payloads[-1].get("proof_kind"), "individual")


class _RecordService:
    def __init__(self, records: list[UnifiedProofSearchRecord]) -> None:
        self.records = {record.search_id: record for record in records}
        self.lookups: list[str] = []

    async def get_record(self, *, corpus, proof_id, session_id=None, search_id=None, run_id=None, access=None):
        if search_id:
            return self.records.get(search_id)
        return next((record for record in self.records.values() if record.proof_id == proof_id), None)

    async def get_records(self, lookups, access=None):
        self.lookups.append([lookup["search_id"] for lookup in lookups])
        return [await self.get_record(**lookup) for lookup in lookups]

    async def search(self, request, access=None):
        records = list(self.records.values())
        if not request.hydrate_lean_code:
            records = [record.model_copy(update={"lean_code": ""}) for record in records]
        return ProofSearchResponse(results=records, result_count=len(records), searched_corpora=request.corpora)


class AssistantCodeLoadingTests(unittest.IsolatedAsyncioTestCase):
    async def test_selected_supports_get_their_code_once(self):
        service = _RecordService([_master_record(), _individual_record()])
        coordinator = AssistantProofSearchCoordinator(service=service)
        pack = _pack(
            AssistantProofSupport.from_record(_master_record(lean_code="")),
            AssistantProofSupport.from_record(_individual_record().model_copy(update={"lean_code": ""})),
        )

        hydrated = await coordinator.hydrate_pack_code(pack)
        again = await coordinator.hydrate_pack_code(pack)

        self.assertEqual(hydrated.results[0].lean_code, MASTER_CODE)
        self.assertTrue(hydrated.results[1].lean_code.startswith("theorem helper"))
        self.assertEqual(again.results[0].lean_code, MASTER_CODE)
        self.assertEqual(service.lookups, [["syntheticlib4:master", "moto:helper"]])
        self.assertEqual(pack.results[0].lean_code, "")

    async def test_code_whose_hash_differs_from_the_selected_support_is_not_used(self):
        service = _RecordService([_master_record().model_copy(update={"lean_code_hash": "other"})])
        coordinator = AssistantProofSearchCoordinator(service=service)
        pack = _pack(AssistantProofSupport.from_record(_master_record(lean_code="")))
        hydrated = await coordinator.hydrate_pack_code(pack)
        self.assertEqual(hydrated.results[0].lean_code, "")

    async def test_the_latest_stored_pack_is_loaded_in_place(self):
        service = _RecordService([_master_record()])
        coordinator = AssistantProofSearchCoordinator(service=service)
        coordinator._packs["target"] = _pack(AssistantProofSupport.from_record(_master_record(lean_code="")))
        coordinator._latest_pack_target_hash = "target"
        await coordinator.hydrate_latest_pack()
        self.assertEqual(coordinator._packs["target"].results[0].lean_code, MASTER_CODE)


class SearchToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_returns_a_master_proof_as_its_outline(self):
        service = _RecordService([_master_record()])
        result = await execute_search_lean_proofs({"action": "search", "query": "master"}, service=service)
        entry = result["results"][0]
        self.assertEqual(entry["proof_kind"], "master_proof")
        self.assertEqual(entry["proof_view"], "outline")
        self.assertIn(SOLVED_STEP_ONE, entry["lean_code"])
        self.assertNotIn("simp", entry["lean_code"])
        self.assertEqual(
            entry["proof_declarations"], ["weight", "helper", "step_one", "step_two", "master"]
        )
        self.assertEqual(entry["lean_code_hash"], "master_code_hash")

    async def test_hydrate_with_declarations_returns_only_those(self):
        service = _RecordService([_master_record()])
        result = await execute_search_lean_proofs(
            {
                "action": "hydrate",
                "source": "syntheticlib4",
                "proof_id": "master_fp",
                "declarations": ["helper", "missing"],
            },
            service=service,
        )
        entry = result["results"][0]
        self.assertEqual(entry["proof_view"], "declarations")
        self.assertEqual(entry["lean_code"], "lemma helper (n : Nat) : n = n := by\n  rfl")
        self.assertEqual(entry["unknown_declarations"], ["missing"])

    async def test_people_browsing_see_the_full_file(self):
        service = _RecordService([_master_record(), _long_individual_record()])
        result = await execute_search_lean_proofs(
            {"action": "search", "query": "master"}, service=service, human_browse=True
        )
        by_id = {entry["proof_id"]: entry for entry in result["results"]}
        self.assertEqual(by_id["master_fp"]["lean_code"], MASTER_CODE)
        self.assertEqual(by_id["shift_main_id"]["lean_code"], LONG_CODE)
        for entry in result["results"]:
            self.assertNotIn("proof_view", entry)

    async def test_short_individual_proofs_keep_their_code(self):
        service = _RecordService([_individual_record()])
        result = await execute_search_lean_proofs({"action": "search", "query": "helper"}, service=service)
        entry = result["results"][0]
        self.assertEqual(entry["proof_kind"], "individual")
        self.assertEqual(entry["proof_view"], "full")
        self.assertEqual(entry["lean_code"], "theorem helper : True := by\n  trivial\n")
        self.assertNotIn("proof_declarations", entry)

    async def test_individual_proofs_whose_outline_saves_too_little_are_returned_whole(self):
        service = _RecordService(
            [
                _individual_record_with(SMALL_SAVING_CODE, "small_fact"),
                _individual_record_with(LOW_RATIO_CODE, "big_main"),
            ]
        )
        result = await execute_search_lean_proofs({"action": "search", "query": "fact"}, service=service)
        by_id = {entry["proof_id"]: entry for entry in result["results"]}
        for name, code in (("small_fact", SMALL_SAVING_CODE), ("big_main", LOW_RATIO_CODE)):
            entry = by_id[f"{name}_id"]
            self.assertEqual(entry["proof_view"], "full")
            self.assertEqual(entry["lean_code"], code)
            self.assertNotIn("proof_declarations", entry)

    async def test_long_individual_proofs_are_returned_as_their_outline(self):
        service = _RecordService([_long_individual_record()])
        result = await execute_search_lean_proofs({"action": "search", "query": "shift"}, service=service)
        entry = result["results"][0]
        self.assertEqual(entry["proof_kind"], "individual")
        self.assertEqual(entry["proof_view"], "outline")
        self.assertIn(LONG_MAIN_OUTLINE, entry["lean_code"])
        self.assertNotIn("Nat.le_trans", entry["lean_code"])
        self.assertEqual(
            entry["proof_declarations"], [f"shift_le_{index}" for index in range(8)] + ["shift_main"]
        )

        hydrated = await execute_search_lean_proofs(
            {
                "action": "hydrate",
                "source": "moto",
                "proof_id": "shift_main_id",
                "declarations": ["shift_le_2"],
            },
            service=service,
        )
        part = hydrated["results"][0]
        self.assertEqual(part["proof_view"], "declarations")
        self.assertTrue(part["lean_code"].startswith("lemma shift_le_2 (a b : Nat)"))
        self.assertIn("Nat.le_trans h (Nat.le_add_right b 2)", part["lean_code"])
        self.assertEqual(part["unknown_declarations"], [])


class ProofsListInjectionTests(unittest.TestCase):
    def _database(self, tmp_dir: str, proofs: list[dict]) -> ProofDatabase:
        database = ProofDatabase()
        database._base_dir = Path(tmp_dir)
        database._root_relative_default = None
        database._index_data = {"proofs": proofs}
        return database

    def test_long_proofs_are_outlined_with_the_notice_and_short_ones_stay_whole(self):
        short_code = "theorem tiny_fact : True := by\n  trivial"
        proofs = [
            {
                "proof_id": "proof_long",
                "run_id": "run-outline",
                "novel": True,
                "novelty_tier": "mathematical_discovery",
                "novelty_scope": "standalone",
                "theorem_name": "shift_main",
                "theorem_statement": LONG_STATEMENT,
                "source_type": "brainstorm",
                "source_id": "topic_001",
                "lean_code": LONG_CODE,
            },
            {
                "proof_id": "proof_short",
                "run_id": "run-outline",
                "novel": True,
                "novelty_tier": "mathematical_discovery",
                "novelty_scope": "standalone",
                "theorem_name": "tiny_fact",
                "theorem_statement": "theorem tiny_fact : True",
                "source_type": "brainstorm",
                "source_id": "topic_001",
                "lean_code": short_code,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            context = self._database(tmp_dir, proofs).get_novel_proofs_for_injection("run-outline")

        self.assertIn(PROOF_OUTLINE_NOTICE, context)
        self.assertLess(context.index(PROOF_OUTLINE_NOTICE), context.index("PROOF 1 ["))
        self.assertIn(f"PROOF 1 [Mathematical Discovery] (id {LONG_HANDLE}): {LONG_STATEMENT}", context)
        self.assertIn(f"{outline_start_line(LONG_HANDLE)}\n", context)
        self.assertIn(LONG_MAIN_OUTLINE, context)
        self.assertIn(entry_end_marker(LONG_HANDLE), context)
        self.assertNotIn("Nat.le_trans", context)
        self.assertIn(f"Lean 4 Code:\n{short_code}", context)
        self.assertEqual(offered_handles(context), [LONG_HANDLE])
        self.assertEqual(lookup_proof(LONG_HANDLE).proof_id, "proof_long")

    def test_a_list_of_short_proofs_has_no_notice(self):
        proofs = [
            {
                "proof_id": "proof_short",
                "run_id": "run-outline",
                "novel": True,
                "novelty_tier": "mathematical_discovery",
                "theorem_name": "tiny_fact",
                "theorem_statement": "theorem tiny_fact : True",
                "lean_code": "theorem tiny_fact : True := by\n  trivial",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            context = self._database(tmp_dir, proofs).get_novel_proofs_for_injection("run-outline")
        self.assertNotIn(PROOF_OUTLINE_NOTICE, context)
        self.assertEqual(offered_handles(context), [])
        self.assertIn("Lean 4 Code:\ntheorem tiny_fact : True := by\n  trivial", context)


if __name__ == "__main__":
    unittest.main()
