"""Outlines of verified Lean 4 proofs: first-layer rendering, budgets, master labels."""
import json
from pathlib import Path

import pytest

from backend.shared.proof_outline import (
    HIDDEN,
    INDIVIDUAL_OUTLINE_BUDGET_CHARS,
    MASTER_OUTLINE_BUDGET_CHARS,
    MAX_LINE_CHARS,
    MIN_OUTLINE_SAVING_CHARS,
    MIN_OUTLINE_SAVING_RATIO,
    NOT_LISTED_RESERVE_CHARS,
    blank_comments,
    build_proof_outline,
    outline_or_full,
)


def _outline(code: str, **kwargs) -> str:
    return build_proof_outline(code, **kwargs).text


# ---------------------------------------------------------------------------
# blank_comments


def test_blank_comments_keeps_length_and_newlines():
    code = 'theorem t : True := by -- why\n  /- a\n  note -/ trivial\n'
    blanked = blank_comments(code)
    assert len(blanked) == len(code)
    assert [i for i, c in enumerate(blanked) if c == "\n"] == [
        i for i, c in enumerate(code) if c == "\n"
    ]
    assert "why" not in blanked
    assert "note" not in blanked
    assert "trivial" in blanked
    # Offsets map one to one onto the original.
    assert blanked.index("trivial") == code.index("trivial")


def test_blank_comments_handles_nested_block_comments():
    code = "a /- outer /- inner -/ still outer -/ b"
    blanked = blank_comments(code)
    assert len(blanked) == len(code)
    assert blanked.strip().split() == ["a", "b"]
    assert "still" not in blanked


def test_blank_comments_blanks_docstrings():
    code = "/-- The lemma about secret_word. -/\ntheorem t : True := trivial"
    blanked = blank_comments(code)
    assert "secret_word" not in blanked
    assert blanked.endswith("theorem t : True := trivial")


def test_blank_comments_strings_only_when_asked():
    code = 'def s : String := "hello -- world"\n#eval s'
    with_strings = blank_comments(code, strings=True)
    assert len(with_strings) == len(code)
    assert "hello" not in with_strings and "world" not in with_strings
    # The quotes themselves stay so the literal's extent is still visible.
    assert with_strings.count('"') == 2
    assert with_strings.endswith("#eval s")
    # Without strings=True the literal's text before the dash is kept.
    assert "hello" in blank_comments(code)


def test_blank_comments_string_with_escaped_quote_and_newline():
    code = 'def s := "a\\"b\nc" ++ x'
    blanked = blank_comments(code, strings=True)
    assert len(blanked) == len(code)
    assert blanked.count("\n") == 1
    assert blanked.endswith(" ++ x")
    assert "a" not in blanked.split('"')[1]


# ---------------------------------------------------------------------------
# First-layer rendering


def test_plain_tactics_are_kept_and_nothing_hidden():
    code = (
        "theorem add_zero' (n : ℕ) : n + 0 = n := by\n"
        "  induction n\n"
        "  simp\n"
        "  omega\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == (
        "theorem add_zero' (n : ℕ) : n + 0 = n := by\n"
        "  induction n\n"
        "  simp\n"
        "  omega"
    )
    assert outline.hides_anything is False


def test_have_with_nested_block_is_hidden():
    code = (
        "theorem pos_ne (n : ℕ) (h : 0 < n) : n ≠ 0 := by\n"
        "  have h1 : 0 < n := by\n"
        "    exact h\n"
        "  omega\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == (
        "theorem pos_ne (n : ℕ) (h : 0 < n) : n ≠ 0 := by\n"
        f"  have h1 : 0 < n := by {HIDDEN}\n"
        "  omega"
    )
    assert "exact h" not in outline.text
    assert outline.hides_anything is True


def test_have_statement_spanning_lines_is_joined():
    code = (
        "theorem br : True := by\n"
        "  have h2 : ∀ x : ℕ, (x + 0 =\n"
        "      x) := by\n"
        "    intro x\n"
        "    simp\n"
        "  have h3 : 1 = 1 ∧\n"
        "      2 = 2 := by\n"
        "    constructor <;> rfl\n"
        "  trivial\n"
    )
    text = _outline(code)
    assert f"  have h2 : ∀ x : ℕ, (x + 0 = x) := by {HIDDEN}" in text.split("\n")
    assert f"  have h3 : 1 = 1 ∧ 2 = 2 := by {HIDDEN}" in text.split("\n")
    assert "intro x" not in text
    assert "constructor" not in text
    assert text.split("\n")[-1] == "  trivial"


def test_term_mode_have_and_obtain_across_lines():
    code = (
        "theorem ob : True := by\n"
        "  obtain ⟨y, hy⟩ : ∃ y : ℕ, y = 0 :=\n"
        "    ⟨0, rfl⟩\n"
        "  trivial\n"
    )
    text = _outline(code)
    # A term-mode body is hidden without inserting a `by`.
    assert f"  obtain ⟨y, hy⟩ : ∃ y : ℕ, y = 0 := {HIDDEN}" in text.split("\n")
    assert "⟨0, rfl⟩" not in text


def test_term_mode_have_without_type_hides_without_by():
    code = (
        "theorem th (p : Prop) (hp : p) : p := by\n"
        "  have h :=\n"
        "    hp\n"
        "  have h2 : p :=\n"
        "    id\n"
        "      hp\n"
        "  have h3 : p := by\n"
        "    exact hp\n"
        "  exact h\n"
    )
    outline = build_proof_outline(code)
    assert outline.text.split("\n") == [
        "theorem th (p : Prop) (hp : p) : p := by",
        f"  have h := {HIDDEN}",
        f"  have h2 : p := {HIDDEN}",
        # An item ending in `by` keeps its `by`.
        f"  have h3 : p := by {HIDDEN}",
        "  exact h",
    ]
    assert outline.hides_anything is True


def test_bullets_with_nested_lines_are_counted():
    code = (
        "theorem both (p q : Prop) (hp : p) (hq : q) : p ∧ q := by\n"
        "  constructor\n"
        "  · exact hp\n"
        "  · apply id\n"
        "    exact hq\n"
        "  · skip\n"
        "    skip\n"
        "    exact hq\n"
    )
    lines = _outline(code).split("\n")
    assert lines[1:] == [
        "  constructor",
        "  · exact hp",
        "  · apply id  -- 1 more line hidden",
        "  · skip  -- 2 more lines hidden",
    ]


def test_by_block_item_without_joinable_head_counts_hidden_lines():
    code = (
        "theorem fc (n : ℕ) : n = n := by\n"
        "  refine (by\n"
        "    rfl)\n"
        "  first | rfl | simp\n"
        "  show n = n; exact (by\n"
        "    rfl)\n"
    )
    lines = _outline(code).split("\n")
    assert lines[1] == "  refine (by  -- 1 more line hidden"
    assert lines[2] == "  first | rfl | simp"


def test_tactic_ending_in_by_is_hidden_with_line_count():
    code = (
        "theorem ex (n : ℕ) : ∃ m, m = n := by\n"
        "  refine ⟨n, ?_⟩\n"
        "  exact by\n"
        "    rfl\n"
        "    done\n"
    )
    lines = _outline(code).split("\n")
    assert lines[-1] == f"  exact by {HIDDEN} (2 lines)"


def test_cases_with_arms():
    code = (
        "theorem zero_or_pos (n : ℕ) : n = 0 ∨ 0 < n := by\n"
        "  cases n with\n"
        "  | zero => simp\n"
        "  | succ k =>\n"
        "    right\n"
        "    exact Nat.succ_pos k\n"
    )
    outline = build_proof_outline(code)
    assert outline.text.split("\n")[1:] == [
        "  cases n with",
        "  | zero => simp",
        f"  | succ k => {HIDDEN}",
    ]
    assert "Nat.succ_pos" not in outline.text
    assert outline.hides_anything is True


def test_equation_arms_in_theorem_body():
    code = (
        "theorem arms : ∀ n : ℕ, n + 0 = n\n"
        "  | 0 => rfl\n"
        "  | k + 1 => by\n"
        "    simp\n"
    )
    assert _outline(code) == (
        "theorem arms : ∀ n : ℕ, n + 0 = n\n"
        "  | 0 => rfl\n"
        f"  | k + 1 => by {HIDDEN}"
    )


def test_calc_keeps_relations_and_hides_justifications():
    code = (
        "theorem chain (a b c d : ℕ) (h1 : a = b) (h2 : b = c) (h3 : c = d) : a = d := by\n"
        "  calc\n"
        "    a = b := by rw [h1]\n"
        "    _ = c +\n"
        "        0 := by\n"
        "      rw [h2]\n"
        "      simp\n"
        "    _ = d := by rw [h3]\n"
    )
    outline = build_proof_outline(code)
    # Each row keeps its relation (joined across continuation lines); the
    # justification is hidden without a `by`.
    assert outline.text.split("\n")[1:] == [
        "  calc",
        f"    a = b := {HIDDEN}",
        f"    _ = c + 0 := {HIDDEN}",
        f"    _ = d := {HIDDEN}",
    ]
    assert "rw [h" not in outline.text
    assert outline.hides_anything is True


def test_calc_with_first_step_on_calc_line():
    code = (
        "theorem c2 (a b c : ℕ) (h1 : a = b) (h2 : b = c) : a = c := by\n"
        "  calc a = b := by\n"
        "        rw [h1]\n"
        "        simp only [Nat.add_zero]\n"
        "    _ = c := by rw [h2]\n"
    )
    outline = build_proof_outline(code)
    assert outline.text.split("\n") == [
        "theorem c2 (a b c : ℕ) (h1 : a = b) (h2 : b = c) : a = c := by",
        f"  calc a = b := {HIDDEN}",
        f"    _ = c := {HIDDEN}",
    ]
    # The first step's nested justification lines are skipped, not shown as steps.
    assert "rw [h1]" not in outline.text
    assert "Nat.add_zero" not in outline.text
    assert outline.hides_anything is True


def test_calc_with_more_than_six_steps_counts_the_rest():
    steps = "".join(f"    _ = x0 := by rw [h{i}]\n" for i in range(8))
    code = (
        "theorem long_chain (x0 : ℕ) : x0 = x0 := by\n"
        "  calc\n"
        "    x0 = x0 := rfl\n"
        f"{steps}"
    )
    lines = _outline(code).split("\n")
    # Nine steps in total: six shown, three counted.
    assert len([line for line in lines if line.endswith(f":= {HIDDEN}")]) == 6
    assert lines[-1] == "    -- 3 more calc steps hidden"


def test_term_mode_one_line_body_is_kept():
    outline = build_proof_outline("theorem idp (p : Prop) (hp : p) : p := hp\n")
    assert outline.text == "theorem idp (p : Prop) (hp : p) : p := hp"
    assert outline.hides_anything is False


def test_term_mode_multi_line_body_shows_first_line():
    code = (
        "theorem pair (p q : Prop) (hp : p) (hq : q) : p ∧ q :=\n"
        "  ⟨hp,\n"
        "   hq⟩\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == (
        "theorem pair (p q : Prop) (hp : p) (hq : q) : p ∧ q := ⟨hp,\n"
        "  -- 1 more line hidden"
    )
    assert outline.hides_anything is True


def test_absolute_value_continuation_line_stays_in_statement():
    # `|x - y| ≤ 0` on its own line is part of the statement, not an equation arm.
    code = (
        "theorem abs_le (x y : ℝ) (h : x = y) :\n"
        "    |x - y| ≤ 0 := by\n"
        "  simp [h]\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == (
        "theorem abs_le (x y : ℝ) (h : x = y) : |x - y| ≤ 0 := by\n"
        "  simp [h]"
    )
    assert outline.hides_anything is False


def test_equation_arm_needs_fat_arrow():
    code = (
        "def pick : ℕ → ℕ\n"
        "  | 0 => 1\n"
        "  | k + 1 => k\n"
        "\n"
        "theorem p : pick 0 = 1 := rfl\n"
    )
    lines = _outline(code, main_name="p").split("\n")
    assert lines[0] == "def pick : ℕ → ℕ  -- body hidden"
    assert lines[1] == "theorem p : pick 0 = 1 := rfl"


def test_same_line_by_tactic_is_kept():
    outline = build_proof_outline("theorem two : 1 + 1 = 2 := by simp\n")
    assert outline.text == "theorem two : 1 + 1 = 2 := by\n  simp"
    assert outline.hides_anything is False


def test_more_than_twelve_steps_are_counted():
    body = "".join(f"  have h{i} : {i} = {i} := rfl\n" for i in range(15))
    code = f"theorem many (n : ℕ) : n = n := by\n{body}  rfl\n"
    outline = build_proof_outline(code)
    lines = outline.text.split("\n")
    assert lines[1] == "  have h0 : 0 = 0 := rfl"
    assert lines[12] == "  have h11 : 11 = 11 := rfl"
    assert lines[-1] == "  -- 4 more steps hidden"
    assert "h12" not in outline.text
    assert outline.hides_anything is True


def test_long_lines_are_clipped():
    names = ", ".join(f"lemma_number_{i}" for i in range(30))
    code = f"theorem clip (n : ℕ) : n = n := by\n  simp only [{names}]\n"
    outline = build_proof_outline(code)
    step = outline.text.split("\n")[1]
    assert step.startswith("  simp only [lemma_number_0")
    assert step.endswith("…")
    assert len(step) <= MAX_LINE_CHARS + 2
    assert "lemma_number_29" not in outline.text
    assert outline.hides_anything is True


def test_definitions_one_line_and_multi_line():
    code = (
        "def f (n : ℕ) : ℕ := n + 1\n"
        "\n"
        "def g (n : ℕ) : ℕ :=\n"
        "  match n with\n"
        "  | 0 => 1\n"
        "  | k + 1 => g k * 2\n"
        "\n"
        "abbrev N := ℕ\n"
        "\n"
        "theorem main : f 1 = 2 := by\n"
        "  rfl\n"
    )
    lines = _outline(code).split("\n")
    assert lines[0] == "def f (n : ℕ) : ℕ := n + 1"
    assert lines[1] == "def g (n : ℕ) : ℕ := …  -- hidden"
    assert lines[2] == "abbrev N := ℕ"
    assert lines[3:] == ["theorem main : f 1 = 2 := by", "  rfl"]
    assert "match" not in "\n".join(lines)


def test_long_one_line_definition_is_hidden():
    code = "def long (n : ℕ) : ℕ := " + " + ".join(["n"] * 80) + "\n"
    outline = build_proof_outline(code)
    assert outline.text == "def long (n : ℕ) : ℕ := …  -- hidden"
    assert outline.hides_anything is True


def test_structure_and_class_bodies_hidden():
    code = (
        "structure Pt where\n"
        "  x : ℕ\n"
        "  y : ℕ\n"
        "\n"
        "class Foo (α : Type) where\n"
        "  foo : α\n"
    )
    outline = build_proof_outline(code)
    assert outline.text.split("\n") == [
        "structure Pt  -- body hidden",
        "class Foo (α : Type)  -- body hidden",
    ]
    assert outline.hides_anything is True


def test_inductive_constructors_hidden():
    code = (
        "inductive Color\n"
        "  | red\n"
        "  | blue\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == "inductive Color  -- body hidden"
    assert outline.hides_anything is True


def test_docstrings_comments_and_attributes_do_not_leak():
    code = (
        "/-- Secret docstring: lemma hidden_name is not real. -/\n"
        "@[simp] theorem visible (n : ℕ) : n = n := by\n"
        "  -- private reasoning comment\n"
        "  rfl /- inline block -/\n"
    )
    outline = build_proof_outline(code)
    assert outline.text == "theorem visible (n : ℕ) : n = n := by\n  rfl"
    for leaked in ("Secret", "hidden_name", "private reasoning", "inline block", "/-", "--"):
        assert leaked not in outline.text


def test_imports_and_non_declaration_commands_are_skipped():
    code = (
        "import Mathlib\n"
        "\n"
        "open Nat\n"
        "\n"
        "namespace Foo\n"
        "\n"
        "theorem t : True := trivial\n"
        "\n"
        "end Foo\n"
    )
    assert _outline(code) == "theorem t : True := trivial"


def test_file_without_declarations_has_empty_outline():
    outline = build_proof_outline("import Mathlib\nopen Nat\n")
    assert outline.text == ""
    assert outline.hides_anything is True
    empty = build_proof_outline("")
    assert empty.text == "" and empty.hides_anything is False


def test_variable_lines_are_listed_on_one_line():
    code = (
        "variable (n : ℕ)\n"
        "  (h : 0 < n)\n"
        "\n"
        "variables (m : ℕ)\n"
        "\n"
        "theorem t : n = n := rfl\n"
    )
    outline = build_proof_outline(code, main_name="t")
    assert outline.text.split("\n") == [
        "variable (n : ℕ) (h : 0 < n)",
        "variables (m : ℕ)",
        "theorem t : n = n := rfl",
    ]
    assert outline.hides_anything is False


def test_long_variable_line_is_clipped():
    binders = " ".join(f"(x{i} : ℕ)" for i in range(40))
    outline = build_proof_outline(f"variable {binders}\n\ntheorem t : True := trivial\n", main_name="t")
    first = outline.text.split("\n")[0]
    assert first.startswith("variable (x0 : ℕ)")
    assert first.endswith("…") and len(first) <= MAX_LINE_CHARS
    assert "x39" not in outline.text
    assert outline.hides_anything is True


def test_statement_alone_forms():
    # Under a tight budget the main theorem is shown as its statement alone:
    # a tactic body keeps `:= by` with the hidden marker on the next line, a
    # term body is hidden inline.
    tactic = "theorem tac (n : ℕ) : n + 0 = n := by\n  have h : n + 0 = n := by\n    simp\n  exact h\n"
    assert _outline(tactic, budget_chars=1) == f"theorem tac (n : ℕ) : n + 0 = n := by\n  {HIDDEN}"
    term = (
        "theorem pair (p q : Prop) (hp : p) (hq : q) : p ∧ q :=\n"
        "  ⟨hp,\n"
        "   hq⟩\n"
    )
    outline = build_proof_outline(term, budget_chars=1)
    assert outline.text == f"theorem pair (p q : Prop) (hp : p) (hq : q) : p ∧ q := {HIDDEN}"
    assert outline.hides_anything is True


def test_crlf_input_matches_lf():
    code = "theorem pos_ne (n : ℕ) (h : 0 < n) : n ≠ 0 := by\n  have h1 : 0 < n := by\n    exact h\n  omega\n"
    assert _outline(code.replace("\n", "\r\n")) == _outline(code)


# ---------------------------------------------------------------------------
# Budgets


def _lemma_with_haves(name: str) -> str:
    body = "".join(f"  have {name}_h{i} : {i} + 0 = {i} := by\n    simp\n" for i in range(6))
    return f"lemma {name} (n : ℕ) : n + 0 = n := by\n{body}  simp\n"


BUDGET_FILE = (
    "import Mathlib\n\n"
    "def helper (n : ℕ) : ℕ := n\n\n"
    + "\n".join(_lemma_with_haves(f"aux{i}") for i in range(4))
    + "\ntheorem main_thm (n : ℕ) : n + 0 = n := by\n  exact aux3 n\n"
)
MAIN_DEEP = "theorem main_thm (n : ℕ) : n + 0 = n := by\n  exact aux3 n"


def _statement_only(name: str) -> str:
    return f"lemma {name} (n : ℕ) : n + 0 = n := by\n  {HIDDEN}"


def test_budget_zero_shows_everything_one_layer_deep():
    outline = build_proof_outline(BUDGET_FILE, main_name="main_thm", budget_chars=0)
    text = outline.text
    for i in range(4):
        for j in range(6):
            assert f"  have aux{i}_h{j} : {j} + 0 = {j} := by {HIDDEN}" in text
    assert text.startswith("def helper (n : ℕ) : ℕ := n\n")
    assert text.endswith(MAIN_DEEP)
    assert "Not listed" not in text
    # A negative budget also means no budget.
    assert _outline(BUDGET_FILE, main_name="main_thm", budget_chars=-5) == text


def test_budget_drops_depth_of_earlier_lemmas_first():
    text = _outline(BUDGET_FILE, main_name="main_thm", budget_chars=1100)
    # Lemmas closest to the main theorem keep their first layer...
    assert f"  have aux3_h0 : 0 + 0 = 0 := by {HIDDEN}" in text
    assert f"  have aux2_h0 : 0 + 0 = 0 := by {HIDDEN}" in text
    # ...earlier ones fall back to their statement alone.
    assert _statement_only("aux1") in text
    assert _statement_only("aux0") in text
    assert "aux1_h0" not in text and "aux0_h0" not in text
    assert "Not listed" not in text
    assert len(text) <= 1100
    # File order is kept.
    order = [text.index(f"lemma aux{i}") for i in range(4)]
    assert order == sorted(order)
    assert text.endswith(MAIN_DEEP)


def test_budget_gives_up_depth_before_declarations():
    # Every declaration fits as its statement alone, but no lemma fits one layer
    # deep: all are listed and none is left out.
    outline = build_proof_outline(BUDGET_FILE, main_name="main_thm", budget_chars=600)
    text = outline.text
    assert "Not listed" not in text
    assert "def helper (n : ℕ) : ℕ := n" in text
    for i in range(4):
        assert _statement_only(f"aux{i}") in text
        assert f"aux{i}_h0" not in text
    assert text.endswith(MAIN_DEEP)
    assert len(text) <= 600 - NOT_LISTED_RESERVE_CHARS
    assert outline.hides_anything is True


def test_budget_leaves_out_lemmas_and_counts_them():
    outline = build_proof_outline(BUDGET_FILE, main_name="main_thm", budget_chars=330)
    text = outline.text
    # The small definition still fits after the two nearest lemmas' statements;
    # the two earliest lemmas are left out and counted.
    assert text.split("\n") == [
        "def helper (n : ℕ) : ℕ := n",
        _statement_only("aux2").split("\n")[0],
        f"  {HIDDEN}",
        _statement_only("aux3").split("\n")[0],
        f"  {HIDDEN}",
        *MAIN_DEEP.split("\n"),
        f"-- Not listed: 0 definitions and 2 lemmas ({len(BUDGET_FILE)} characters of Lean 4 in total).",
    ]
    # The closing count line fits inside the budget.
    assert len(text) <= 330
    assert outline.hides_anything is True


def test_main_theorem_is_listed_even_over_budget():
    outline = build_proof_outline(BUDGET_FILE, main_name="main_thm", budget_chars=20)
    lines = outline.text.split("\n")
    assert lines[:2] == ["theorem main_thm (n : ℕ) : n + 0 = n := by", f"  {HIDDEN}"]
    assert lines[2] == (
        f"-- Not listed: 1 definitions and 4 lemmas ({len(BUDGET_FILE)} characters of Lean 4 in total)."
    )
    assert outline.hides_anything is True


def test_default_budgets():
    # Enough lemmas that even their statements alone overflow the master budget.
    lemmas = "\n".join(_lemma_with_haves(f"big{i}") for i in range(200))
    code = lemmas + "\ntheorem top : True := trivial\n"
    individual = _outline(code, main_name="top")
    _, _, not_listed = individual.rpartition("\n")
    # The listed declarations and the count line fit the budget.
    assert len(individual) <= INDIVIDUAL_OUTLINE_BUDGET_CHARS
    assert not_listed.startswith("-- Not listed: 0 definitions and ")
    assert individual == _outline(code, main_name="top", budget_chars=INDIVIDUAL_OUTLINE_BUDGET_CHARS)
    master = _outline(code, main_name="top", master=True, step_names=["big39"])
    assert master == _outline(
        code, main_name="top", master=True, step_names=["big39"], budget_chars=MASTER_OUTLINE_BUDGET_CHARS
    )
    _, _, master_not_listed = master.rpartition("\n")
    assert len(master) <= MASTER_OUTLINE_BUDGET_CHARS
    assert master_not_listed.startswith("-- Not listed: 0 definitions and ")
    # The larger master budget lists more of the file.
    assert master.count("\nlemma big") > individual.count("\nlemma big")


# ---------------------------------------------------------------------------
# Main theorem selection and master proofs


MASTER_FILE = (
    "theorem step_a (n : ℕ) : n + 0 = n := by\n"
    "  simp\n"
    "\n"
    "theorem step_b (n : ℕ) : 0 + n = n := by\n"
    "  have h : 0 + n = n := by\n"
    "    simp\n"
    "  exact h\n"
    "\n"
    "lemma helper_c : True := trivial\n"
    "\n"
    "namespace Big\n"
    "theorem main (n : ℕ) : n + 0 = 0 + n := by\n"
    "  rw [step_a, step_b]\n"
    "end Big\n"
)


def test_master_labels_and_step_parents():
    text = _outline(
        MASTER_FILE,
        master=True,
        main_name="main",
        step_names=["step_a", "step_b"],
        step_parents={"step_b": "step_a", "step_a": "step_a"},
    )
    assert text.split("\n") == [
        "-- solved step",
        "theorem step_a (n : ℕ) : n + 0 = n := by",
        "  simp",
        "-- solved step (part of step_a)",
        "theorem step_b (n : ℕ) : 0 + n = n := by",
        f"  have h : 0 + n = n := by {HIDDEN}",
        "  exact h",
        "lemma helper_c : True := trivial",
        "-- master theorem",
        "theorem main (n : ℕ) : n + 0 = 0 + n := by",
        "  rw [step_a, step_b]",
    ]


def test_master_without_step_names_treats_other_theorems_as_steps():
    text = _outline(MASTER_FILE, master=True, main_name="Big.main")
    assert text.count("-- solved step") == 3
    assert "-- master theorem\ntheorem main" in text


def test_master_steps_always_listed_over_budget():
    outline = build_proof_outline(
        MASTER_FILE,
        master=True,
        main_name="main",
        step_names=["step_a", "step_b"],
        budget_chars=10,
    )
    text = outline.text
    assert "-- solved step\ntheorem step_a (n : ℕ) : n + 0 = n := by" in text
    assert "-- solved step\ntheorem step_b (n : ℕ) : 0 + n = n := by" in text
    assert "-- master theorem\ntheorem main" in text
    assert "helper_c" not in text
    assert text.endswith(
        f"-- Not listed: 0 definitions and 1 lemmas ({len(MASTER_FILE)} characters of Lean 4 in total)."
    )


def test_non_master_has_no_labels():
    text = _outline(MASTER_FILE, main_name="main", step_names=["step_a"])
    assert "-- solved step" not in text
    assert "-- master theorem" not in text


SUFFIX_FILE = (
    "theorem Pkg.first_fact (n : ℕ) : n + 0 = n := by\n"
    "  simp\n"
    "\n"
    "theorem last_fact (n : ℕ) : 0 + n = n := by\n"
    "  simp\n"
)


@pytest.mark.parametrize("main_name", ["first_fact", "Pkg.first_fact", "Other.first_fact"])
def test_main_name_matches_by_last_component(main_name):
    # Under a tight budget only the main theorem is listed, so the chosen main
    # (not the last theorem) is the one that survives.
    text = _outline(SUFFIX_FILE, main_name=main_name, budget_chars=10)
    assert text.split("\n")[:2] == [
        "theorem Pkg.first_fact (n : ℕ) : n + 0 = n := by",
        f"  {HIDDEN}",
    ]
    assert "last_fact" not in text
    assert "-- Not listed: 0 definitions and 1 lemmas" in text


def test_namespaced_main_name_matches_short_declaration():
    text = _outline(MASTER_FILE, main_name="Big.main", budget_chars=10)
    assert text.startswith("theorem main (n : ℕ) : n + 0 = 0 + n := by\n")
    assert "step_a (n" not in text


def test_unknown_main_name_falls_back_to_last_theorem():
    code = (
        "lemma a1 : 1 = 1 := by\n  rfl\n"
        "theorem z1 : 2 = 2 := by\n  rfl\n"
        "lemma a2 : 3 = 3 := by\n  rfl\n"
    )
    text = _outline(code, main_name="does_not_exist", budget_chars=1)
    assert text.split("\n")[:2] == ["lemma a2 : 3 = 3 := by", f"  {HIDDEN}"]
    assert "-- Not listed: 0 definitions and 2 lemmas" in text
    # Same choice with no main name at all.
    assert _outline(code, budget_chars=1) == text


def test_main_theorem_statement_survives_indented_definition_in_its_block():
    # Lean accepts an indented command; the scaffold parser keeps it in the
    # theorem's block, and the outline must still show the theorem.
    code = (
        "-- note\n"
        " def u : Prop := True\n"
        "\n"
        "theorem t : u := by\n"
        "  trivial\n"
    )
    text = _outline(code, main_name="t")
    # The declaration keyword is the block's own column-0 command.
    assert text.split("\n")[:2] == ["theorem t : u := by", "  trivial"]


def test_main_theorem_listed_after_inline_comment_with_dashes():
    code = (
        "def u : Nat := 1 /- note: a--b -/\n"
        "\n"
        "theorem t : u = 1 := by\n"
        "  rfl\n"
    )
    assert _outline(code, main_name="t").split("\n") == [
        "def u : Nat := 1",
        "theorem t : u = 1 := by",
        "  rfl",
    ]


# ---------------------------------------------------------------------------
# outline_or_full


def test_outline_or_full_returns_full_code_when_nothing_hidden():
    code = "theorem two : 1 + 1 = 2 := by\n  simp\n"
    assert outline_or_full(code) == (code.strip(), False)


def test_outline_or_full_returns_full_code_when_outline_not_shorter():
    code = (
        "theorem sf (p : Prop) (hp : p) : p := by\n"
        "  have h : p := by\n"
        "    exact hp\n"
        "  exact h\n"
    )
    assert build_proof_outline(code).hides_anything is True
    assert outline_or_full(code) == (code.strip(), False)


def test_outline_or_full_returns_outline_for_long_proof():
    body = "".join(
        f"  have h{i} : {i} + 0 = {i} := by\n"
        "    simp only [Nat.add_zero]\n"
        "    have inner : True := by\n"
        "      trivial\n"
        "    rfl\n"
        for i in range(8)
    )
    code = f"theorem long_one (n : ℕ) : n = n := by\n{body}  rfl\n"
    text, is_outline = outline_or_full(code, main_name="long_one")
    assert is_outline is True
    assert text == build_proof_outline(code.strip(), main_name="long_one").text
    saving = len(code.strip()) - len(text)
    assert saving >= MIN_OUTLINE_SAVING_CHARS
    assert saving >= MIN_OUTLINE_SAVING_RATIO * len(code.strip())
    assert "Nat.add_zero" not in text


def _saving_threshold_file(plain_lemmas: int) -> str:
    plain = "".join(
        f"lemma plain{i} (n : ℕ) : n + {i} = {i} + n := by\n  omega\n" for i in range(plain_lemmas)
    )
    nested = "".join(f"    have q{j} : {j} + 0 = {j} := by simp\n" for j in range(10))
    return plain + f"theorem main_t (n : ℕ) : n = n := by\n  have big : True := by\n{nested}    trivial\n  rfl\n"


def test_outline_or_full_needs_both_saving_thresholds():
    # Enough characters saved, and a large enough share: outlined.
    small = _saving_threshold_file(0).strip()
    text, is_outline = outline_or_full(small, main_name="main_t")
    assert is_outline is True
    assert len(small) - len(text) >= MIN_OUTLINE_SAVING_CHARS
    # The same hidden block in a file of fully shown lemmas saves as many
    # characters, but under 20% of the code: shown in full.
    large = _saving_threshold_file(40).strip()
    outline = build_proof_outline(large, main_name="main_t")
    saving = len(large) - len(outline.text)
    assert outline.hides_anything is True
    assert saving >= MIN_OUTLINE_SAVING_CHARS
    assert saving < MIN_OUTLINE_SAVING_RATIO * len(large)
    assert outline_or_full(large, main_name="main_t") == (large, False)


def test_outline_or_full_needs_minimum_character_saving():
    # Most of a short proof is hidden, but under 300 characters: shown in full.
    nested = "".join(f"    have q{j} : {j} + 0 = {j} := by simp\n" for j in range(6))
    code = f"theorem main_t (n : ℕ) : n = n := by\n  have big : True := by\n{nested}    trivial\n  rfl"
    outline = build_proof_outline(code, main_name="main_t")
    saving = len(code) - len(outline.text)
    assert outline.hides_anything is True
    assert saving >= MIN_OUTLINE_SAVING_RATIO * len(code)
    assert saving < MIN_OUTLINE_SAVING_CHARS
    assert outline_or_full(code, main_name="main_t") == (code, False)


def test_outline_or_full_master_that_hides_nothing_returns_full_code():
    code = "theorem only : 1 + 1 = 2 := by\n  simp\n"
    assert outline_or_full(code, master=True, main_name="only") == (code.strip(), False)


def test_outline_or_full_master_outlined_without_saving_threshold():
    # A master proof that hides something is outlined even when the outline
    # (with its labels) saves little or nothing.
    text, is_outline = outline_or_full(
        MASTER_FILE, master=True, main_name="main", step_names=["step_a", "step_b"]
    )
    assert is_outline is True
    assert len(MASTER_FILE.strip()) - len(text) < MIN_OUTLINE_SAVING_CHARS
    assert text.startswith("-- solved step\ntheorem step_a")
    assert f"  have h : 0 + n = n := by {HIDDEN}" in text


def test_outline_or_full_empty_and_declaration_free_code():
    assert outline_or_full("") == ("", False)
    assert outline_or_full("  \n ") == ("", False)
    assert outline_or_full(None) == ("", False)
    assert outline_or_full("import Mathlib\n", master=True) == ("import Mathlib", False)


# ---------------------------------------------------------------------------
# Real stored proofs (local data only)

_DATA_ROOT = Path(__file__).resolve().parents[2] / "backend" / "data" / "auto_sessions"


def _stored_proof_sample(limit: int = 30) -> list:
    if not _DATA_ROOT.is_dir():
        return []
    records = []
    for path in sorted(_DATA_ROOT.glob("*/proofs/proof_*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and str(record.get("lean_code") or "").strip():
            records.append(record)
    if not records:
        return []
    step = max(1, len(records) // limit)
    return records[::step][:limit]


def test_outline_properties_over_stored_proofs():
    from backend.shared.lean_scaffold import parse_blocks

    sample = _stored_proof_sample()
    if not sample:
        pytest.skip("no stored proof records in the local data root")
    for record in sample:
        code = record["lean_code"]
        master = record.get("proof_kind") == "master_proof"
        name = str(record.get("theorem_name") or "")
        budget = MASTER_OUTLINE_BUDGET_CHARS if master else INDIVIDUAL_OUTLINE_BUDGET_CHARS
        outline = build_proof_outline(code, main_name=name, master=master)
        text = outline.text
        assert text, name
        assert len(text) <= max(len(code), budget) + 300, name
        assert "/-" not in text and "-/" not in text, name
        # Statements are shown whole; every rendered proof line is bounded.
        for line in text.split("\n"):
            if line.startswith(" "):
                assert len(line) <= 200, (name, line[:80])
        short = name.rsplit(".", 1)[-1]
        declared = {block.name.rsplit(".", 1)[-1] for block in parse_blocks(code) if block.name}
        if short in declared:
            assert short in text, name
        text_or_full, is_outline = outline_or_full(code, main_name=name, master=master)
        if is_outline and not master:
            assert len(text_or_full) < len(code.strip()), name


def test_absolute_value_with_lambda_stays_in_the_statement():
    code = (
        "lemma abs_sum_le (s : Finset ℕ) (f : ℕ → ℝ) :\n"
        "    |s.sum f| ≤ s.sum (fun a => |f a|) := by\n"
        "  have h : True := by\n"
        "    trivial\n"
        "  exact Finset.abs_sum_le_sum_abs f s\n"
    )
    outline = build_proof_outline(code, main_name="abs_sum_le", budget_chars=1)
    assert outline.text.startswith(
        "lemma abs_sum_le (s : Finset ℕ) (f : ℕ → ℝ) : |s.sum f| ≤ s.sum (fun a => |f a|) := by"
    )


def test_match_inside_a_statement_stays_in_the_statement():
    code = (
        "theorem pick_some (x : Option ℕ) (h : x = some 1) :\n"
        "    (match x with\n"
        "    | some n => n\n"
        "    | none => 0) = 1 := by\n"
        "  subst h\n"
        "  rfl\n"
    )
    outline = build_proof_outline(code, main_name="pick_some", budget_chars=0)
    first = outline.text.splitlines()[0]
    assert first.endswith("= 1 := by")
    assert "| none => 0)" in first
