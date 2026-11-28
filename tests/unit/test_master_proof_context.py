"""Verified proofs in model context: outlines, expansion, and fit order."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import backend.autonomous.memory.proof_database as proof_database_module
from backend.aggregator.core.rag_manager import RAGManager
from backend.shared import master_proof_context as context
from backend.shared import proof_outline
from backend.shared.master_proof_context import (
    ASSISTANT_MEMORY_END,
    ASSISTANT_MEMORY_START,
    PROOF_OUTLINE_CLOSED_NOTICE,
    PROOF_OUTLINE_NOTICE,
    PROOFS_BLOCK_END,
    PROOFS_BLOCK_START,
    ContextPart,
    apply_expansion_result,
    assistant_memory_part,
    build_review_prompt,
    build_solved_template,
    entry_end_marker,
    fit_review_prompt,
    inline_full_proofs,
    list_declarations,
    lookup_proof,
    note_context_part,
    noted_context_parts,
    offered_handles,
    outline_start_line,
    parse_expansion_request,
    parse_review_selection,
    proof_handle,
    proofs_list_part,
    render_proof_entry,
    select_declarations,
    summary_from_state_payload,
)
from backend.shared.master_proof_expansion import (
    MASTER_PROOF_EXPANSION_EVENT,
    ExpansionCall,
    offers_proof_expansion,
    resolve_proof_expansions,
)
from backend.shared.models import DocumentChunk, MasterProofStep, MasterProofSummary

MASTER_CODE = """import Mathlib

def weight (n : Nat) : Nat := n + 1

lemma helper (n : Nat) : n = n := by
  rfl

lemma step_one (n : Nat) : n + 0 = n := by
  have h : n + 0 = n := by
    simp
  exact h

lemma step_two (n : Nat) :
    0 + n = n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    omega

theorem master (n : Nat) : n + 0 = n ∧ 0 + n = n := by
  constructor
  · have first := step_one n
    exact first
  · exact step_two n
"""
SUMMARY = MasterProofSummary(
    master_key="key",
    root_theorem_name="master",
    scaffold_revision=2,
    total_attempts=7,
    steps=[
        MasterProofStep(name="step_one", signature="lemma step_one (n : Nat) : n + 0 = n", failed_attempts=2),
        MasterProofStep(name="step_two", signature="lemma step_two (n : Nat) : 0 + n = n", parent="step_one"),
    ],
)
HANDLE = proof_handle(MASTER_CODE.strip())
STEP_ONE_FULL = (
    "lemma step_one (n : Nat) : n + 0 = n := by\n  have h : n + 0 = n := by\n    simp\n  exact h"
)
STEP_TWO_FULL = (
    "lemma step_two (n : Nat) :\n    0 + n = n := by\n  induction n with\n"
    "  | zero => rfl\n  | succ k ih =>\n    omega"
)
# An individual proof long enough that its outline hides code and saves at least
# MIN_OUTLINE_SAVING_CHARS characters and MIN_OUTLINE_SAVING_RATIO of the code.
_SIMP_ALL = "simp only [Nat.add_zero, Nat.zero_add, Nat.add_comm, Nat.add_assoc, Nat.add_left_comm]"
LONG_CODE = f"""theorem add_zero_twice (n : Nat) : n + 0 + 0 = n := by
  have h1 : n + 0 = n := by
    rw [Nat.add_zero]
    omega
    {_SIMP_ALL}
  have h2 : n + 0 + 0 = n + 0 := by
    simp only [Nat.add_zero]
    {_SIMP_ALL}
  have h3 : n + 0 + 0 = n := by
    rw [h2]
    {_SIMP_ALL}
    {_SIMP_ALL}
    exact h1
  exact h3"""
# A proof whose outline would hide code but save too little to be worth it.
SMALL_SAVING_CODE = """theorem add_zero_once (n : Nat) : n + 0 = n := by
  have h1 : n + 0 = n := by
    rw [Nat.add_zero]
  exact h1"""
SHORT_CODE = "theorem small : True := by\n  trivial"


def _response(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


def _text(response: dict) -> str:
    return response["choices"][0]["message"]["content"]


def _master_entry() -> list[str]:
    entry, offered = render_proof_entry(
        heading="PROOF 1 [Mathematical Discovery]",
        proof_id="proof_001",
        theorem_name="master",
        theorem_statement="Both additions with zero are the identity.",
        lean_code=MASTER_CODE.strip(),
        proof_kind="master_proof",
        summary=SUMMARY,
        source_line="Source: brainstorm topic_001",
    )
    assert offered
    return entry


def _proofs_block(extra: str = "") -> str:
    return "\n".join(
        [PROOFS_BLOCK_START, PROOF_OUTLINE_NOTICE, *_master_entry(), "---", extra, PROOFS_BLOCK_END]
    )


def _expanded_section(review: str) -> str:
    """The expanded proof shown in a review prompt, without the quoted original task."""
    return review.split("EXPANDED PROOF ", 1)[1]


class SolvedTemplateTests(unittest.TestCase):
    def test_template_labels_steps_and_main_theorem_and_hides_nested_proofs(self):
        template = build_solved_template(MASTER_CODE, SUMMARY)

        self.assertIn("-- solved step\nlemma step_one (n : Nat) : n + 0 = n := by", template)
        self.assertIn(
            "-- solved step (part of step_one)\nlemma step_two (n : Nat) : 0 + n = n := by", template
        )
        self.assertEqual(template.count("-- solved step"), 2)
        self.assertIn(
            "-- master theorem\ntheorem master (n : Nat) : n + 0 = n ∧ 0 + n = n := by", template
        )
        # The first layer of each proof is shown; every nested sub-proof is hidden.
        self.assertIn("  have h : n + 0 = n := by sorry  -- hidden\n  exact h", template)
        self.assertIn("  | succ k ih => sorry  -- hidden", template)
        self.assertIn("  · have first := step_one n  -- 1 more line hidden", template)
        self.assertIn("  · exact step_two n", template)
        for hidden in ("simp", "omega", "exact first"):
            self.assertNotIn(hidden, template)
        # Within the budget, supporting declarations are listed too, in file order.
        self.assertLess(template.index("def weight"), template.index("lemma helper"))
        self.assertLess(template.index("lemma helper"), template.index("lemma step_one"))
        self.assertNotIn("Not listed", template)

    def test_a_small_budget_drops_depth_before_declarations_and_counts_what_is_left_out(self):
        template = build_solved_template(MASTER_CODE, SUMMARY, budget_chars=300)
        # The main theorem and every solved step are always listed.
        for name in ("lemma step_one", "lemma step_two", "theorem master"):
            self.assertIn(name, template)
        self.assertIn("lemma step_two (n : Nat) : 0 + n = n := by\n  sorry  -- hidden", template)
        self.assertNotIn("def weight", template)
        self.assertNotIn("lemma helper", template)
        self.assertIn("-- Not listed: 1 definitions and 1 lemmas", template)

    def test_no_budget_outlines_every_declaration_one_layer_deep(self):
        tight = build_solved_template(MASTER_CODE, SUMMARY, budget_chars=1)
        unbounded = build_solved_template(MASTER_CODE, SUMMARY, budget_chars=0)
        self.assertIn("Not listed", tight)
        self.assertNotIn("Not listed", unbounded)
        self.assertIn("def weight (n : Nat) : Nat := n + 1", unbounded)
        self.assertIn("  have h : n + 0 = n := by sorry  -- hidden", unbounded)

    def test_template_without_a_recorded_scaffold_treats_every_lemma_as_a_step(self):
        template = build_solved_template(MASTER_CODE, None)
        self.assertEqual(template.count("-- solved step"), 3)
        self.assertIn("-- solved step\nlemma helper", template)
        self.assertIn("-- master theorem\ntheorem master", template)

    def test_summary_is_read_from_a_master_proof_state_document(self):
        summary = summary_from_state_payload(
            {
                "master_key": "abc",
                "root_name": "master",
                "scaffold_revision": 3,
                "total_attempts": 9,
                "scaffold_attempts": [{}, {}],
                "nodes": {
                    "step_one": {
                        "name": "step_one",
                        "signature": "lemma step_one : True",
                        "parent": "",
                        "depth": 0,
                        "attempts": [{}, {}, {}],
                    }
                },
            }
        )
        self.assertEqual(summary.root_theorem_name, "master")
        self.assertEqual(summary.total_attempts, 9)
        self.assertEqual(summary.scaffold_failed_attempts, 2)
        self.assertEqual(summary.steps[0].failed_attempts, 3)

    def test_declarations_resolve_by_name_and_by_the_definitions_selector(self):
        self.assertEqual(
            [item.name for item in list_declarations(MASTER_CODE)],
            ["weight", "helper", "step_one", "step_two", "master"],
        )
        found, unknown = select_declarations(MASTER_CODE, ["step_two", "definitions", "missing", "Ns.helper"])
        self.assertEqual([item.name for item in found], ["weight", "helper", "step_two"])
        self.assertEqual(unknown, ["missing"])
        self.assertEqual(found[-1].text, STEP_TWO_FULL)


class RenderProofEntryTests(unittest.TestCase):
    def test_a_short_individual_proof_is_shown_in_full_and_not_offered(self):
        lines, offered = render_proof_entry(
            heading="PROOF 2 [Mathematical Discovery]",
            proof_id="proof_002",
            theorem_name="small",
            theorem_statement="True holds.",
            lean_code=SHORT_CODE,
            source_line="Source: paper paper_001",
        )
        self.assertFalse(offered)
        self.assertEqual(
            lines,
            [
                "PROOF 2 [Mathematical Discovery]: True holds.",
                "Source: paper paper_001",
                "Lean 4 Code:",
                SHORT_CODE,
            ],
        )
        text = "\n".join(lines)
        self.assertNotIn("pf_", text)
        self.assertEqual(offered_handles(text), [])

    def test_a_long_individual_proof_is_outlined_registered_and_offered(self):
        lines, offered = render_proof_entry(
            heading="PROOF 3 [Mathematical Discovery]",
            proof_id="proof_003",
            theorem_name="add_zero_twice",
            theorem_statement="Adding zero twice changes nothing.",
            lean_code=LONG_CODE,
        )
        handle = proof_handle(LONG_CODE)
        self.assertTrue(offered)
        self.assertRegex(handle, r"^pf_[0-9a-f]{12}$")
        self.assertEqual(
            lines[0], f"PROOF 3 [Mathematical Discovery] (id {handle}): Adding zero twice changes nothing."
        )
        self.assertEqual(lines[1], outline_start_line(handle))
        self.assertEqual(lines[1], f"Outline of proof {handle}:")
        self.assertEqual(lines[-1], entry_end_marker(handle))
        self.assertEqual(lines[-1], f"[end of proof {handle}]")
        outline = lines[2]
        self.assertIn("  have h1 : n + 0 = n := by sorry  -- hidden", outline)
        self.assertIn("  exact h3", outline)
        self.assertNotIn("rw [Nat.add_zero]", outline)
        self.assertLessEqual(
            len(outline), len(LONG_CODE) - proof_outline.MIN_OUTLINE_SAVING_CHARS
        )
        self.assertNotIn("MASTER PROOF", lines[0])

        registered = lookup_proof(handle)
        self.assertEqual(
            (registered.proof_id, registered.lean_code, registered.proof_kind),
            ("proof_003", LONG_CODE, "individual"),
        )
        self.assertEqual(offered_handles("\n".join(lines)), [handle])

    def test_an_outline_that_saves_too_little_shows_the_full_code(self):
        # The outline would hide one nested line, but saves under the threshold.
        _text, is_outline = proof_outline.outline_or_full(SMALL_SAVING_CODE, main_name="add_zero_once")
        self.assertFalse(is_outline)
        handle = proof_handle(SMALL_SAVING_CODE)
        lines, offered = render_proof_entry(
            heading="PROOF 4 [Mathematical Discovery]",
            proof_id="proof_004",
            theorem_name="add_zero_once",
            theorem_statement="Adding zero once changes nothing.",
            lean_code=SMALL_SAVING_CODE,
        )
        self.assertFalse(offered)
        self.assertEqual(lines[-2:], ["Lean 4 Code:", SMALL_SAVING_CODE])
        self.assertEqual(offered_handles("\n".join(lines)), [])
        self.assertNotIn(handle, "\n".join(lines))

    def test_a_master_proof_that_hides_nothing_is_shown_in_full(self):
        code = "lemma step_one : True := trivial\n\ntheorem master : True := step_one"
        lines, offered = render_proof_entry(
            heading="PROOF 5 [Mathematical Discovery]",
            proof_id="proof_005",
            theorem_name="master",
            theorem_statement="True holds.",
            lean_code=code,
            proof_kind="master_proof",
            summary=MasterProofSummary(
                master_key="tiny",
                root_theorem_name="master",
                steps=[MasterProofStep(name="step_one", signature="lemma step_one : True")],
            ),
        )
        self.assertFalse(offered)
        self.assertEqual(lines[-2:], ["Lean 4 Code:", code])
        self.assertEqual(offered_handles("\n".join(lines)), [])

    def test_a_master_proof_is_always_outlined_with_its_label(self):
        lines = _master_entry()
        self.assertEqual(
            lines[0],
            f"PROOF 1 [Mathematical Discovery] (MASTER PROOF, id {HANDLE}): "
            "Both additions with zero are the identity.",
        )
        self.assertEqual(lines[1], "Source: brainstorm topic_001")
        self.assertEqual(lines[2], f"Outline of proof {HANDLE}:")
        self.assertEqual(lines[3], build_solved_template(MASTER_CODE.strip(), SUMMARY))
        self.assertEqual(lookup_proof(HANDLE).proof_kind, "master_proof")

    def test_the_heading_may_leave_out_the_statement(self):
        lines, _offered = render_proof_entry(
            heading="GROUP MEMBER proof_003",
            proof_id="proof_003",
            theorem_name="add_zero_twice",
            theorem_statement="Adding zero twice changes nothing.",
            lean_code=LONG_CODE,
            statement_in_heading=False,
        )
        self.assertEqual(lines[0], f"GROUP MEMBER proof_003 (id {proof_handle(LONG_CODE)})")


class InlineFullProofsTests(unittest.TestCase):
    def _prompt(self) -> tuple[str, str]:
        individual, offered = render_proof_entry(
            heading="PROOF 2 [Mathematical Discovery]",
            proof_id="proof_003",
            theorem_name="add_zero_twice",
            theorem_statement="Adding zero twice changes nothing.",
            lean_code=LONG_CODE,
        )
        self.assertTrue(offered)
        prompt = "\n".join(
            [
                "TASK",
                PROOFS_BLOCK_START,
                PROOF_OUTLINE_NOTICE,
                *_master_entry(),
                "---",
                *individual,
                "---",
                PROOFS_BLOCK_END,
            ]
        )
        return prompt, proof_handle(LONG_CODE)

    def test_individual_proofs_are_inlined_in_full_when_they_fit(self):
        prompt, handle = self._prompt()
        inlined = inline_full_proofs(prompt, lambda text: True)

        self.assertIn(f"Lean 4 Code:\n{LONG_CODE}\n[closed proof {handle}]", inlined)
        self.assertNotIn(outline_start_line(handle), inlined)
        # The master proof stays its solved template.
        self.assertIn(outline_start_line(HANDLE), inlined)
        self.assertIn("-- master theorem", inlined)
        self.assertNotIn(STEP_ONE_FULL, inlined)
        self.assertIn(f"[closed proof {HANDLE}]", inlined)
        # Such a call has no expansion step: the offer notice becomes the closed
        # notice (still explaining hidden code) and every offer is closed.
        self.assertNotIn(PROOF_OUTLINE_NOTICE, inlined)
        self.assertEqual(inlined.count(PROOF_OUTLINE_CLOSED_NOTICE), 1)
        self.assertNotIn("expand_proof", inlined)
        self.assertEqual(offered_handles(inlined), [])
        self.assertFalse(offers_proof_expansion([{"role": "user", "content": inlined}]))

    def test_an_individual_proof_that_does_not_fit_stays_an_outline(self):
        prompt, handle = self._prompt()
        inlined = inline_full_proofs(prompt, lambda text: False)

        self.assertIn(outline_start_line(handle), inlined)
        self.assertIn("have h1 : n + 0 = n := by sorry  -- hidden", inlined)
        self.assertNotIn("rw [Nat.add_zero]", inlined)
        self.assertIn(f"[closed proof {handle}]", inlined)
        self.assertNotIn(PROOF_OUTLINE_NOTICE, inlined)
        self.assertEqual(offered_handles(inlined), [])
        self.assertLess(len(inlined), len(prompt))

    def test_each_entry_is_inlined_only_if_it_fits(self):
        prompt, handle = self._prompt()
        other_code = LONG_CODE.replace("add_zero_twice", "add_zero_twice_again")
        other, offered = render_proof_entry(
            heading="PROOF 3 [Mathematical Discovery]",
            proof_id="proof_004",
            theorem_name="add_zero_twice_again",
            theorem_statement="Adding zero twice still changes nothing.",
            lean_code=other_code,
        )
        self.assertTrue(offered)
        other_handle = proof_handle(other_code)
        prompt = prompt.replace(PROOFS_BLOCK_END, "\n".join([*other, "---", PROOFS_BLOCK_END]))
        self.assertEqual(offered_handles(prompt), [HANDLE, handle, other_handle])

        # The first proof's full code is too large for this call; the second's is not.
        inlined = inline_full_proofs(prompt, lambda text: LONG_CODE not in text)
        self.assertIn(outline_start_line(handle), inlined)
        self.assertNotIn(LONG_CODE, inlined)
        self.assertIn(f"Lean 4 Code:\n{other_code}\n[closed proof {other_handle}]", inlined)
        self.assertEqual(offered_handles(inlined), [])

    def _listed_twice(self) -> tuple[str, str]:
        """The same proof in the proofs list and again in Assistant memory."""
        prompt, handle = self._prompt()
        individual, _offered = render_proof_entry(
            heading="SUPPORT 1",
            proof_id="proof_003",
            theorem_name="add_zero_twice",
            theorem_statement="Adding zero twice changes nothing.",
            lean_code=LONG_CODE,
        )
        memory = "\n".join([ASSISTANT_MEMORY_START, *individual, ASSISTANT_MEMORY_END])
        return f"{prompt}\n{memory}", handle

    def test_every_listing_of_a_proof_is_inlined(self):
        prompt, handle = self._listed_twice()
        self.assertEqual(prompt.count(outline_start_line(handle)), 2)
        inlined = inline_full_proofs(prompt, lambda text: True)
        self.assertEqual(inlined.count(f"Lean 4 Code:\n{LONG_CODE}\n[closed proof {handle}]"), 2)
        self.assertNotIn(outline_start_line(handle), inlined)
        self.assertNotIn(entry_end_marker(handle), inlined)
        # The Assistant memory block is still whole after inlining.
        self.assertIn(LONG_CODE, assistant_memory_part(inlined).text)

    def test_a_proof_is_inlined_only_if_all_its_listings_fit(self):
        prompt, handle = self._listed_twice()
        # Room for one copy of the full code, not two: both listings stay outlines.
        inlined = inline_full_proofs(prompt, lambda text: text.count(LONG_CODE) < 2)
        self.assertNotIn(LONG_CODE, inlined)
        self.assertEqual(inlined.count(outline_start_line(handle)), 2)
        self.assertEqual(inlined.count(f"[closed proof {handle}]"), 2)
        self.assertEqual(offered_handles(inlined), [])

    def test_a_copied_start_line_without_its_own_entry_is_left_alone(self):
        prompt, handle = self._prompt()
        # A stray start line before another proof's entry must not be used as its start.
        stray = f"QUOTED: {outline_start_line(handle)}\n"
        prompt = prompt.replace("TASK\n", f"TASK\n{stray}", 1)
        inlined = inline_full_proofs(prompt, lambda text: True)
        self.assertIn(stray, inlined)
        self.assertIn(f"Lean 4 Code:\n{LONG_CODE}\n[closed proof {handle}]", inlined)
        self.assertIn("-- master theorem", inlined)


class ExpansionContractTests(unittest.TestCase):
    def test_only_a_bare_request_is_an_expansion_request(self):
        request = parse_expansion_request(json.dumps({"expand_proof": HANDLE}))
        self.assertEqual((request.handle, request.declarations), (HANDLE, ()))
        partial = parse_expansion_request(
            json.dumps({"expand_proof": HANDLE, "declarations": ["step_one", "definitions"]})
        )
        self.assertEqual(partial.declarations, ("step_one", "definitions"))
        # A role answer that merely mentions the key is the role's answer.
        self.assertIsNone(parse_expansion_request(json.dumps({"expand_proof": HANDLE, "submission": "text"})))
        self.assertIsNone(parse_expansion_request(json.dumps({"expand_proof": "proof_001"})))
        self.assertIsNone(parse_expansion_request(json.dumps({"expand_proof": "mp_55f150907c5d"})))
        self.assertIsNone(parse_expansion_request('{"decision": "accept"}'))
        self.assertIsNone(parse_expansion_request("not json expand_proof"))

    def test_the_old_master_proof_request_key_is_not_a_request(self):
        self.assertIsNone(parse_expansion_request(json.dumps({"expand_master_proof": HANDLE})))
        self.assertIsNone(
            parse_expansion_request(json.dumps({"expand_master_proof": HANDLE, "declarations": ["step_one"]}))
        )

    def test_review_reply_contract(self):
        selection = parse_review_selection('{"keep_declarations": ["step_one"], "notes": "reuse"}')
        self.assertEqual((selection.keep, selection.notes), (("step_one",), "reuse"))
        self.assertEqual(parse_review_selection('{"keep_declarations": []}').keep, ())
        with self.assertRaises(ValueError):
            parse_review_selection('{"notes": "no list"}')

    def test_entry_registers_the_proof_and_offers_then_withdraws_expansion(self):
        block = _proofs_block()
        self.assertEqual(offered_handles(block), [HANDLE])
        self.assertEqual(lookup_proof(HANDLE).lean_code, MASTER_CODE.strip())
        self.assertNotIn("simp", block)
        self.assertIn(f"(MASTER PROOF, id {HANDLE})", block)
        self.assertTrue(offers_proof_expansion([{"role": "user", "content": block}]))

        kept = apply_expansion_result(block, HANDLE, "RESULT", keep_offer=True)
        self.assertEqual(offered_handles(kept), [HANDLE])
        closed = apply_expansion_result(block, HANDLE, "RESULT")
        self.assertEqual(offered_handles(closed), [])
        self.assertIn(
            f"RESULT\n[end of proof {HANDLE}; its expansion was already used for this task]", closed
        )
        self.assertFalse(offers_proof_expansion([{"role": "user", "content": closed}]))

    def test_a_proof_listed_twice_closes_everywhere_once_expanded(self):
        doubled = f"{_proofs_block()}\nASSISTANT\n{entry_end_marker(HANDLE)}"
        closed = apply_expansion_result(doubled, HANDLE, "RESULT")
        self.assertEqual(offered_handles(closed), [])
        self.assertEqual(closed.count("its expansion was already used for this task"), 2)

    def test_noted_context_is_kept_per_kind_and_ignores_small_text(self):
        note_context_part("papers", "short")
        before = len(noted_context_parts())
        note_context_part("papers", "p" * 400)
        note_context_part("papers", "p" * 400)
        note_context_part("brainstorms", "b" * 400)
        parts = noted_context_parts()
        self.assertEqual(len(parts), before + 2)
        self.assertEqual([part.kind for part in parts[-2:]], ["papers", "brainstorms"])

    def test_assistant_memory_block_is_found_whole(self):
        block = f"{ASSISTANT_MEMORY_START}\nsupport one\nsupport two\n{ASSISTANT_MEMORY_END}"
        part = assistant_memory_part(f"TASK\n---\n{block}\nAFTER")
        self.assertEqual((part.kind, part.text), ("assistant", block))
        self.assertIsNone(assistant_memory_part("TASK without memory"))
        self.assertIsNone(assistant_memory_part(f"{ASSISTANT_MEMORY_START}\nunterminated"))

    def test_assistant_memory_is_the_last_block_in_the_prompt(self):
        # A quoted copy of the start line earlier in the task is not the real block.
        quoted = f"{ASSISTANT_MEMORY_START}\nquoted support\n{ASSISTANT_MEMORY_END}"
        real = f"{ASSISTANT_MEMORY_START}\nreal support\n{ASSISTANT_MEMORY_END}"
        part = assistant_memory_part(f"TASK\n{quoted}\nPAPER\n{real}\nEND")
        self.assertEqual(part.text, real)
        stray = assistant_memory_part(f"TASK mentions {ASSISTANT_MEMORY_START} once\n{real}")
        self.assertEqual(stray.text, real)

    def test_code_registered_as_a_master_proof_keeps_its_master_kind(self):
        code = MASTER_CODE.strip() + "\n-- registry kind test"
        handle = context.register_proof(
            proof_id="proof_m", theorem_name="master", theorem_statement="s",
            lean_code=code, proof_kind="master_proof",
        )
        again = context.register_proof(
            proof_id="", theorem_name="", theorem_statement="", lean_code=code,
        )
        self.assertEqual(again, handle)
        registered = lookup_proof(handle)
        self.assertEqual(registered.proof_kind, "master_proof")
        # Empty fields fall back to what was registered before.
        self.assertEqual((registered.proof_id, registered.theorem_name), ("proof_m", "master"))
        # So a tool call never inlines its full file, wherever it is listed.
        prompt = "\n".join(
            [PROOFS_BLOCK_START, PROOF_OUTLINE_NOTICE, outline_start_line(handle), "outline",
             entry_end_marker(handle), PROOFS_BLOCK_END]
        )
        inlined = inline_full_proofs(prompt, lambda text: True)
        self.assertNotIn(code, inlined)
        self.assertIn(f"outline\n[closed proof {handle}]", inlined)

    def test_the_registry_forgets_the_oldest_proof_beyond_its_limit(self):
        self.assertEqual(context.MAX_REGISTERED_PROOFS, 2048)
        first = context.register_proof(
            proof_id="p_first", theorem_name="t", theorem_statement="s", lean_code="registry first"
        )
        for index in range(context.MAX_REGISTERED_PROOFS):
            context.register_proof(
                proof_id=f"p_{index}", theorem_name="t", theorem_statement="s",
                lean_code=f"registry filler {index}",
            )
        self.assertIsNone(lookup_proof(first))
        self.assertIsNotNone(lookup_proof(proof_handle("registry filler 0")))
        self.assertIsNotNone(lookup_proof(proof_handle(f"registry filler {context.MAX_REGISTERED_PROOFS - 1}")))


class ReviewFitTests(unittest.IsolatedAsyncioTestCase):
    """Other context makes room in the order Assistant memory, proofs list, papers, brainstorms."""

    ASSISTANT = f"{ASSISTANT_MEMORY_START}\n" + "memory " * 300 + f"\n{ASSISTANT_MEMORY_END}"
    PROOFS = PROOFS_BLOCK_START + "\n" + "proofs " * 300 + "\n" + PROOFS_BLOCK_END
    PAPER = "paper " * 300
    BRAINSTORM = "brainstorm " * 300

    def _task(self, *, assistant: bool = False) -> str:
        memory = f"\n{self.ASSISTANT}" if assistant else ""
        return (
            f"ROLE INSTRUCTIONS\n{self.PROOFS}\nPAPER:\n{self.PAPER}\nBRAINSTORM:\n{self.BRAINSTORM}"
            f"{memory}\nEND"
        )

    def _parts(self, task: str) -> list[ContextPart]:
        # Listed out of order on purpose: the drop order is fixed, not the list order.
        parts = [
            proofs_list_part(task),
            ContextPart("brainstorms", self.BRAINSTORM),
            ContextPart("papers", self.PAPER),
        ]
        memory = assistant_memory_part(task)
        if memory is not None:
            parts.append(memory)
        return parts

    async def _fit(self, limit: int, *, assistant: bool = False):
        calls: list[str] = []

        async def retrieve(kind, text, budget):
            calls.append(kind)
            return f"<{kind} excerpts>"

        task = self._task(assistant=assistant)
        fit = await fit_review_prompt(
            task_text=task,
            parts=self._parts(task),
            build=lambda text: "REVIEW\n" + text + "\nEXPANDED",
            fits=lambda prompt: len(prompt) <= limit,
            count_tokens=len,
            retrieve=retrieve,
        )
        return fit, calls

    async def test_nothing_moves_when_the_review_already_fits(self):
        fit, calls = await self._fit(10**6)
        self.assertEqual((fit.actions, calls), ([], []))
        self.assertIn(self.PROOFS, fit.prompt)

    async def test_the_proofs_list_moves_to_retrieval_first(self):
        fit, calls = await self._fit(len(self._task()) - 1500)
        self.assertEqual((fit.actions, calls), (["proofs:retrieval"], ["proofs"]))
        self.assertNotIn(self.PROOFS, fit.prompt)
        self.assertIn("<proofs excerpts>", fit.prompt)
        self.assertIn(self.PAPER, fit.prompt)
        self.assertIn(self.BRAINSTORM, fit.prompt)

    async def test_assistant_memory_makes_room_before_the_proofs_list(self):
        task = self._task(assistant=True)
        fit, calls = await self._fit(len(task) - 1500, assistant=True)
        self.assertEqual((fit.actions, calls), (["assistant:retrieval"], ["assistant"]))
        self.assertNotIn(self.ASSISTANT, fit.prompt)
        self.assertIn("[Assistant memory was moved to retrieval", fit.prompt)
        self.assertIn("<assistant excerpts>", fit.prompt)
        self.assertIn(self.PROOFS, fit.prompt)

        all_moved, calls = await self._fit(700, assistant=True)
        self.assertEqual(calls, ["assistant", "proofs", "papers", "brainstorms"])
        self.assertEqual(
            all_moved.actions,
            ["assistant:retrieval", "proofs:retrieval", "papers:retrieval", "brainstorms:retrieval"],
        )

        # When excerpts must be cut too, Assistant memory's go first.
        cut, _calls = await self._fit(len(all_moved.prompt) - 1, assistant=True)
        self.assertEqual(
            cut.actions, ["assistant:cut", "proofs:retrieval", "papers:retrieval", "brainstorms:retrieval"]
        )
        self.assertIn("[Assistant memory was removed to make room", cut.prompt)
        self.assertIn("<proofs excerpts>", cut.prompt)

    async def test_papers_then_brainstorms_follow_in_order(self):
        fit, calls = await self._fit(len(self.BRAINSTORM) + 900)
        self.assertEqual(calls, ["proofs", "papers"])
        self.assertEqual(fit.actions, ["proofs:retrieval", "papers:retrieval"])
        self.assertIn(self.BRAINSTORM, fit.prompt)

        fit, calls = await self._fit(700)
        self.assertEqual(calls, ["proofs", "papers", "brainstorms"])
        self.assertEqual(fit.actions, ["proofs:retrieval", "papers:retrieval", "brainstorms:retrieval"])
        for kind in ("proofs", "papers", "brainstorms"):
            self.assertIn(f"<{kind} excerpts>", fit.prompt)

    async def test_retrieved_excerpts_are_cut_in_the_same_order_only_if_still_too_large(self):
        all_moved, _calls = await self._fit(700)
        self.assertEqual(
            all_moved.actions, ["proofs:retrieval", "papers:retrieval", "brainstorms:retrieval"]
        )
        # One character too small for all three in retrieval: the proofs excerpts go first.
        first, _calls = await self._fit(len(all_moved.prompt) - 1)
        self.assertEqual(first.actions, ["proofs:cut", "papers:retrieval", "brainstorms:retrieval"])
        self.assertNotIn("<proofs excerpts>", first.prompt)
        self.assertIn("<papers excerpts>", first.prompt)

        second, _calls = await self._fit(len(first.prompt) - 1)
        self.assertEqual(second.actions, ["proofs:cut", "papers:cut", "brainstorms:retrieval"])
        self.assertIn("<brainstorms excerpts>", second.prompt)

        third, calls = await self._fit(len(second.prompt) - 1)
        self.assertEqual(third.actions, ["proofs:cut", "papers:cut", "brainstorms:cut"])
        self.assertEqual(calls, ["proofs", "papers", "brainstorms"])
        self.assertEqual(third.prompt.count("removed to make room"), 3)

        # Smaller than everything cut: nothing fits, and no retrieval is spent finding out.
        nothing, calls = await self._fit(len(third.prompt) - 1)
        self.assertIsNone(nothing.prompt)
        self.assertEqual(calls, [])


class ExpansionFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.prompt = f"TASK INSTRUCTIONS\n{_proofs_block()}\nAnswer in JSON."
        self.events: list[tuple[str, dict]] = []
        self.answer_prompts: list[str] = []
        self.review_prompts: list[list[dict]] = []

    def _call(self, answers: list[str], reviews: list[str], *, limit: int = 10**6) -> ExpansionCall:
        async def generate(messages):
            self.answer_prompts.append(messages[0]["content"])
            return _response(answers.pop(0))

        async def generate_review(messages):
            self.review_prompts.append(messages)
            return _response(reviews.pop(0))

        async def broadcast(event, payload):
            self.events.append((event, payload))

        return ExpansionCall(
            task_id="agg_sub1_001",
            role_id="aggregator_submitter_1",
            model="model/x",
            messages=[{"role": "user", "content": self.prompt}],
            generate=generate,
            generate_review=generate_review,
            fits=lambda text: len(text) <= limit,
            response_text=_text,
            broadcast=broadcast,
            route_fields={"workflow_mode": "aggregator"},
        )

    async def test_an_ordinary_answer_passes_through_untouched(self):
        answer = _response('{"submission": "idea"}')
        self.assertIs(await resolve_proof_expansions(self._call([], []), answer), answer)
        self.assertEqual((self.answer_prompts, self.events), ([], []))

    async def test_chosen_declarations_are_carried_verbatim_into_the_reissued_task(self):
        call = self._call(
            ['{"submission": "final"}'],
            ['{"keep_declarations": ["step_two", "not_real"], "notes": "reuse the zero-add step"}'],
        )
        result = await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": HANDLE})))

        self.assertEqual(_text(result), '{"submission": "final"}')
        review = self.review_prompts[0][0]["content"]
        self.assertTrue(review.startswith("PROOF EXPANSION REVIEW"))
        self.assertIn(MASTER_CODE.strip(), review)
        self.assertIn("TASK INSTRUCTIONS", review)
        reissued = self.answer_prompts[0]
        self.assertIn(STEP_TWO_FULL, reissued)
        self.assertNotIn(STEP_ONE_FULL, reissued)
        self.assertIn("Your review note: reuse the zero-add step", reissued)
        self.assertEqual(offered_handles(reissued), [])
        event, payload = self.events[0]
        self.assertEqual(event, MASTER_PROOF_EXPANSION_EVENT)
        self.assertEqual(payload["outcome"], "carried")
        self.assertEqual(payload["kept_declarations"], ["step_two"])
        self.assertEqual(payload["workflow_mode"], "aggregator")
        self.assertEqual(payload["proof_kind"], "master_proof")
        self.assertEqual(
            payload["message"],
            "Proof expansion: the model viewed master proof `master` and carried 1 declaration into its task.",
        )

    async def test_an_individual_proof_outline_can_be_expanded_too(self):
        individual, offered = render_proof_entry(
            heading="PROOF 2 [Mathematical Discovery]",
            proof_id="proof_003",
            theorem_name="add_zero_twice",
            theorem_statement="Adding zero twice changes nothing.",
            lean_code=LONG_CODE,
        )
        self.assertTrue(offered)
        handle = proof_handle(LONG_CODE)
        self.prompt = "\n".join(
            ["TASK INSTRUCTIONS", PROOFS_BLOCK_START, PROOF_OUTLINE_NOTICE, *individual, PROOFS_BLOCK_END]
        )
        call = self._call(['{"submission": "final"}'], ['{"keep_declarations": ["add_zero_twice"]}'])
        await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": handle})))

        self.assertIn(LONG_CODE, _expanded_section(self.review_prompts[0][0]["content"]))
        self.assertIn(LONG_CODE, self.answer_prompts[0])
        payload = self.events[0][1]
        self.assertEqual((payload["proof_kind"], payload["proof_id"]), ("individual", "proof_003"))
        self.assertIn("viewed proof `add_zero_twice` and carried 1 declaration", payload["message"])

    async def test_partial_view_shows_only_the_requested_declarations(self):
        call = self._call(['{"submission": "final"}'], ['{"keep_declarations": []}'])
        await resolve_proof_expansions(
            call,
            _response(json.dumps({"expand_proof": HANDLE, "declarations": ["step_one"]})),
        )
        expanded = _expanded_section(self.review_prompts[0][0]["content"])
        self.assertIn(STEP_ONE_FULL, expanded)
        self.assertNotIn("def weight", expanded)
        self.assertNotIn("lemma step_two", expanded)
        self.assertEqual(self.events[0][1]["outcome"], "nothing_carried")
        self.assertIn("carried nothing forward", self.answer_prompts[0])

    async def test_a_malformed_review_gets_one_repair_then_carries_nothing(self):
        call = self._call(['{"submission": "final"}'], ["not json", "still not json"])
        await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": HANDLE})))
        self.assertEqual(len(self.review_prompts), 2)
        self.assertEqual(self.review_prompts[1][1]["role"], "assistant")
        self.assertEqual(self.events[0][1]["outcome"], "nothing_carried")

    async def test_a_second_request_for_the_same_proof_is_returned_to_the_role(self):
        repeat = json.dumps({"expand_proof": HANDLE})
        call = self._call([repeat], ['{"keep_declarations": ["step_one"]}'])
        result = await resolve_proof_expansions(call, _response(repeat))
        self.assertEqual(_text(result), repeat)
        self.assertEqual(len(self.review_prompts), 1)

    async def test_the_old_request_key_is_returned_to_the_role_unexpanded(self):
        old = _response(json.dumps({"expand_master_proof": HANDLE}))
        self.assertIs(await resolve_proof_expansions(self._call([], []), old), old)
        self.assertEqual((self.review_prompts, self.events), ([], []))

    async def test_too_large_to_view_keeps_the_offer_for_named_declarations(self):
        # The full file never fits; a single declaration does.
        limit = len(self.prompt) + 900
        partial = json.dumps({"expand_proof": HANDLE, "declarations": ["step_one"]})
        call = self._call(
            [partial, '{"submission": "final"}'],
            ['{"keep_declarations": ["step_one"]}'],
            limit=limit,
        )
        long_code = MASTER_CODE.strip() + "\n" + "\n".join(f"-- pad {i}" * 20 for i in range(200))
        handle = context.register_proof(
            proof_id="proof_009",
            theorem_name="master",
            theorem_statement="s",
            lean_code=long_code,
            proof_kind="master_proof",
        )
        self.prompt = self.prompt.replace(HANDLE, handle)
        call.messages = [{"role": "user", "content": self.prompt}]
        partial = partial.replace(HANDLE, handle)
        call_answers = [partial, '{"submission": "final"}']

        async def generate(messages):
            self.answer_prompts.append(messages[0]["content"])
            return _response(call_answers.pop(0))

        call.generate = generate
        result = await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": handle})))

        self.assertEqual(_text(result), '{"submission": "final"}')
        self.assertEqual([payload["outcome"] for _event, payload in self.events], ["too_large", "carried"])
        self.assertIn("does not fit this role's context", self.answer_prompts[0])
        self.assertEqual(offered_handles(self.answer_prompts[0]), [handle])
        self.assertIn(STEP_ONE_FULL, self.answer_prompts[1])


class ExpansionAuditTests(unittest.IsolatedAsyncioTestCase):
    """Regressions from the implementation audit."""

    PROMPT_HEAD = "TASK INSTRUCTIONS"

    def _prompt(self) -> str:
        return "\n".join([self.PROMPT_HEAD, _proofs_block(), "Answer in JSON."])

    def _call(self, prompt: str, answers: list[str], reviews: list[str], fits):
        prompts: list[str] = []
        events: list[tuple[str, dict]] = []

        async def generate(messages):
            prompts.append(messages[0]["content"])
            return _response(answers.pop(0))

        async def generate_review(messages):
            return _response(reviews.pop(0))

        async def broadcast(event, payload):
            events.append((event, payload))

        call = ExpansionCall(
            task_id="agg_sub1_001",
            role_id="aggregator_submitter_1",
            model="model/x",
            messages=[{"role": "user", "content": prompt}],
            generate=generate,
            generate_review=generate_review,
            fits=fits,
            response_text=_text,
            broadcast=broadcast,
        )
        return call, prompts, events

    async def test_a_task_with_no_room_closes_viewing_instead_of_asking_forever(self):
        prompt = self._prompt()
        # The review step fits, but the task itself cannot take a single extra character.
        call, prompts, events = self._call(
            prompt,
            ['{"submission": "final"}'],
            ['{"keep_declarations": ["step_one"]}'],
            lambda text: text.startswith("PROOF EXPANSION REVIEW") or len(text) <= len(prompt),
        )
        result = await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": HANDLE})))

        self.assertEqual(_text(result), '{"submission": "final"}')
        reissued = prompts[0]
        self.assertLessEqual(len(reissued), len(prompt))
        self.assertEqual(offered_handles(reissued), [])
        self.assertNotIn("expand_proof", reissued)
        self.assertIn(f"[closed proof {HANDLE}]", reissued)
        self.assertFalse(offers_proof_expansion([{"role": "user", "content": reissued}]))
        self.assertEqual(events[0][1]["outcome"], "no_room")
        self.assertIn("so proof viewing was closed for this task", events[0][1]["message"])

    async def test_declarations_that_do_not_fit_are_dropped_whole_from_the_end(self):
        prompt = self._prompt()
        counted: list[int] = []

        def fits(text: str) -> bool:
            counted.append(len(text))
            # Room for the result line and two short declarations, not all five.
            return text.startswith("PROOF EXPANSION REVIEW") or len(text) <= len(prompt) + 330

        call, prompts, events = self._call(
            prompt,
            ['{"submission": "final"}'],
            ['{"keep_declarations": ["weight", "helper", "step_one", "step_two", "master"]}'],
            fits,
        )
        await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": HANDLE})))

        payload = events[0][1]
        self.assertEqual(payload["outcome"], "carried")
        self.assertEqual(payload["kept_declarations"], ["weight", "helper"])
        self.assertEqual(payload["omitted_count"], 3)
        self.assertIn("def weight (n : Nat) : Nat := n + 1", prompts[0])
        self.assertNotIn(STEP_ONE_FULL, prompts[0])
        self.assertNotIn("exact first", prompts[0])
        self.assertIn("3 further chosen declaration(s) were left out", prompts[0])
        # Bisection, not one count per dropped declaration.
        self.assertLessEqual(len(counted), 8)

    async def test_each_expansion_is_its_own_activity_row(self):
        ids = []
        for _ in range(2):
            call, _prompts, events = self._call(
                self._prompt(), ['{"submission": "final"}'], ['{"keep_declarations": []}'], lambda text: True
            )
            await resolve_proof_expansions(call, _response(json.dumps({"expand_proof": HANDLE})))
            ids.append(events[0][1]["event_id"])
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(HANDLE in event_id for event_id in ids))

    async def test_retrieval_never_indexes_when_it_could_push_real_content_out(self):
        import backend.aggregator.core.rag_manager as rag_module
        from backend.shared import master_proof_expansion as expansion
        from backend.shared.config import rag_config

        calls: list[str] = []

        class FullIndex:
            chunks_by_size = {512: [object()] * rag_config.max_chunks_per_size}
            document_count = 3

            async def add_text(self, *args, **kwargs):
                calls.append("add")

            async def retrieve(self, *args, **kwargs):
                calls.append("retrieve")

            async def remove_document(self, *args, **kwargs):
                calls.append("remove")

        original = rag_module.rag_manager
        rag_module.rag_manager = FullIndex()
        try:
            evidence = await expansion.retrieve_context_evidence(
                "papers", "paper text " * 200, 500, "query"
            )
        finally:
            rag_module.rag_manager = original
        self.assertEqual((evidence, calls), ("", []))

    def test_withdrawing_offers_never_lengthens_the_prompt(self):
        prompt = self._prompt()
        closed = context.withdraw_expansion_offers(prompt)
        self.assertLess(len(closed), len(prompt))
        self.assertEqual(offered_handles(closed), [])
        self.assertNotIn(PROOF_OUTLINE_NOTICE, closed)
        # The notice is replaced, not deleted: hidden code is still explained.
        self.assertEqual(closed.count(PROOF_OUTLINE_CLOSED_NOTICE), 1)
        self.assertLess(closed.index(PROOF_OUTLINE_CLOSED_NOTICE), closed.index("-- master theorem"))
        self.assertNotIn("expand_proof", closed)
        self.assertIn("never an unproved part", closed)
        self.assertIn("-- master theorem", closed)
        self.assertIn(f"Outline of proof {HANDLE}:", closed)
        self.assertIn(f"[closed proof {HANDLE}]", closed)


class ProofListInjectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name) / "proofs"
        self.directory.mkdir(parents=True)

    def _record(self, proof_id: str, lean_code: str, **extra) -> dict:
        return {
            "proof_id": proof_id,
            "theorem_statement": f"Statement of {proof_id}.",
            "theorem_name": "master",
            "source_type": "brainstorm",
            "source_id": "topic_001",
            "lean_code": lean_code,
            "novel": True,
            "novelty_tier": "mathematical_discovery",
            "created_at": "2026-11-12T00:00:00",
            **extra,
        }

    def _master_record(self) -> dict:
        return self._record(
            "proof_001",
            MASTER_CODE.strip(),
            proof_kind="master_proof",
            master_proof=SUMMARY.model_dump(mode="json"),
        )

    def _database(self, records: list[dict]):
        for record in records:
            (self.directory / f"proof_{record['proof_id']}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )
        database = proof_database_module.ProofDatabase()
        database.set_base_dir(self.directory)
        return database

    async def test_proofs_enter_as_outlines_and_short_proofs_in_full(self):
        database = self._database(
            [
                self._master_record(),
                self._record("proof_002", SHORT_CODE, theorem_name="small"),
                self._record("proof_003", LONG_CODE, theorem_name="add_zero_twice"),
            ]
        )
        await database.initialize()
        block = database.get_novel_proofs_for_injection()
        long_handle = proof_handle(LONG_CODE)

        self.assertIn(PROOF_OUTLINE_NOTICE, block)
        # The notice says outright that the stored proofs have no placeholder.
        self.assertIn("complete, Lean 4 verified proofs", block)
        self.assertIn(
            "`sorry  -- hidden`, lines ending in `hidden`, `…`, and `-- Not listed` only mark "
            "verified Lean 4 code left out of this prompt, never an unproved part",
            block,
        )
        self.assertIn("using the `pf_...` id shown in that proof's heading", block)
        self.assertIn(f"(MASTER PROOF, id {HANDLE}): Statement of proof_001.", block)
        self.assertIn("-- master theorem", block)
        self.assertIn("-- solved step", block)
        self.assertIn("sorry  -- hidden", block)
        self.assertNotIn("exact first", block)
        # A long individual proof is outlined and offered too.
        self.assertIn(f"(id {long_handle}): Statement of proof_003.", block)
        self.assertIn(f"Outline of proof {long_handle}:", block)
        self.assertNotIn("rw [Nat.add_zero]", block)
        # A short individual proof still enters with its full Lean code.
        self.assertIn(f"Lean 4 Code:\n{SHORT_CODE}", block)
        self.assertEqual(sorted(offered_handles(block)), sorted([HANDLE, long_handle]))
        self.assertTrue(block.startswith(PROOFS_BLOCK_START) and block.endswith(PROOFS_BLOCK_END))

    async def test_a_list_of_only_short_proofs_carries_no_expansion_notice(self):
        database = self._database([self._record("proof_002", SHORT_CODE, theorem_name="small")])
        await database.initialize()
        block = database.get_novel_proofs_for_injection()
        self.assertIn(SHORT_CODE, block)
        self.assertNotIn(PROOF_OUTLINE_NOTICE, block)
        self.assertNotIn("expand_proof", block)
        self.assertEqual(offered_handles(block), [])

    async def test_a_stored_proof_built_as_a_master_proof_is_linked_on_load(self):
        database = self._database([self._record("proof_001", MASTER_CODE.strip(), attempt_count=1)])
        masters = self.directory / "master_proofs"
        masters.mkdir()
        state = {
            "master_key": "feedbeef",
            "status": "verified",
            "root_name": "master",
            "scaffold_code": MASTER_CODE,
            "scaffold_revision": 2,
            "total_attempts": 7,
            "scaffold_attempts": [],
            "nodes": {"step_one": {"name": "step_one", "signature": "lemma step_one (n : Nat) : n + 0 = n"}},
        }
        (masters / "master_proof_feedbeef.json").write_text(json.dumps(state), encoding="utf-8")
        (masters / "master_proof_unfinished.json").write_text(
            json.dumps({**state, "master_key": "unfinished", "status": "solving"}), encoding="utf-8"
        )
        await database.initialize()

        proof = await database.get_proof("proof_001")
        self.assertEqual(proof.proof_kind, "master_proof")
        self.assertEqual(proof.master_proof.master_key, "feedbeef")
        self.assertEqual(proof.attempt_count, 7)
        self.assertEqual([step.name for step in proof.master_proof.steps], ["step_one"])
        self.assertEqual(proof.lean_code, MASTER_CODE.strip())
        stored = json.loads((self.directory / "proof_proof_001.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["proof_kind"], "master_proof")
        self.assertIn("(MASTER PROOF, id", database.get_novel_proofs_for_injection())

        # A state file is read once; an unchanged one is not re-read on later loads.
        examined = set(database._master_link_examined)
        self.assertEqual(len(examined), 1)
        database._index_data = None
        await database.initialize()
        self.assertEqual(database._master_link_examined, examined)

    async def test_outlines_are_prepared_when_the_store_loads(self):
        proof_outline._outline.cache_clear()
        database = self._database(
            [
                self._master_record(),
                self._record("proof_003", LONG_CODE, theorem_name="add_zero_twice"),
            ]
        )
        await database.initialize()
        # Every proof is warmed, not only master proofs.
        self.assertEqual(proof_outline._outline.cache_info().currsize, 2)
        database.get_novel_proofs_for_injection()
        info = proof_outline._outline.cache_info()
        self.assertEqual((info.currsize, info.misses), (2, 2))
        self.assertGreaterEqual(info.hits, 2)


class OneOffRetrievalSourceTests(unittest.TestCase):
    def test_one_off_sources_are_read_only_by_a_retrieval_that_names_them(self):
        def chunk(source: str) -> DocumentChunk:
            return DocumentChunk.model_construct(source_file=source)

        one_off = f"{context.EPHEMERAL_RAG_SOURCE_PREFIX}papers_abc"
        chunks = [chunk("paper.txt"), chunk(one_off)]
        scope = RAGManager._filter_chunks_by_source_scope

        self.assertEqual([item.source_file for item in scope(chunks)], ["paper.txt"])
        self.assertEqual(
            [item.source_file for item in scope(chunks, include_sources=[one_off])], [one_off]
        )
        self.assertEqual(
            [item.source_file for item in scope(chunks, include_source_prefixes=["master_proof"])], []
        )


class ReviewPromptTests(unittest.TestCase):
    def test_contract_precedes_working_context_and_the_reminder_is_last(self):
        prompt = build_review_prompt(
            handle=HANDLE, expanded_code="lemma x : True := trivial", task_text="TASK", partial=False
        )
        self.assertTrue(prompt.startswith("PROOF EXPANSION REVIEW"))
        contract = prompt.index("keep_declarations")
        self.assertLess(contract, prompt.index("TASK"))
        self.assertLess(prompt.index("TASK"), prompt.index("lemma x : True"))
        self.assertTrue(prompt.rstrip().endswith('"notes": "optional short note on how the kept declarations help your task"}'))


if __name__ == "__main__":
    unittest.main()
