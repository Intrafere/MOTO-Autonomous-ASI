"""Opt-in: the Lean hypothesis check against a real Lean 4 + Mathlib workspace.

Skipped unless ``MOTO_REAL_LEAN_WORKSPACE`` names a ready workspace folder. The
workspace is only read: each probe file is written to the test's temp folder.
"""
import os
import subprocess

import pytest

from backend.shared.lean4_client import (
    _build_hypothesis_probe_source,
    _parse_hypothesis_probe_output,
)

WORKSPACE = os.environ.get("MOTO_REAL_LEAN_WORKSPACE", "").strip()
MARKER = "MOTO_HYPOTHESIS_PROBE_real"

pytestmark = pytest.mark.skipif(
    not WORKSPACE, reason="set MOTO_REAL_LEAN_WORKSPACE to a ready Lean workspace"
)

# (what the file shows, expected status, Lean source whose main theorem is `t`)
CASES = [
    (
        "by_contra proof",
        "not_shown",
        "import Mathlib\n"
        "theorem t (n : Nat) (h : 2 < n) : 1 < n := by\n"
        "  by_contra hc\n"
        "  exact absurd h (by omega)\n",
    ),
    (
        "negated conclusion",
        "not_shown",
        "import Mathlib\n"
        "def Hard (n : Nat) : Prop := ∃ k, n = k + 1 ∧ k = n\n"
        "theorem t (n : Nat) (h : 2 < n) : ¬ Hard n := by\n"
        "  rintro ⟨k, a, b⟩\n"
        "  omega\n",
    ),
    (
        "dead case branch",
        "not_shown",
        "import Mathlib\n"
        "theorem t (n : Nat) (h : 0 < n) : ∃ k, n = k + 1 := by\n"
        "  cases n with\n"
        "  | zero => exact absurd h (lt_irrefl 0)\n"
        "  | succ k => exact ⟨k, rfl⟩\n",
    ),
    (
        "impossibility False",
        "not_applicable",
        "import Mathlib\n"
        "def Hard (n : Nat) : Prop := ∃ k, n = k + 1 ∧ k = n\n"
        "theorem t (n : Nat) (h : Hard n) : False := by\n"
        "  obtain ⟨k, a, b⟩ := h; omega\n",
    ),
    (
        "impossibility 0=1",
        "not_applicable",
        "import Mathlib\n"
        "def Hard (n : Nat) : Prop := ∃ k, n = k + 1 ∧ k = n\n"
        "theorem t (n : Nat) (h : Hard n) : (0:Nat) = 1 := by\n"
        "  obtain ⟨k, a, b⟩ := h; omega\n",
    ),
    (
        "no hypotheses",
        "not_applicable",
        "import Mathlib\n"
        "theorem t (n : Nat) : n + 0 = n := rfl\n",
    ),
    (
        "helper vacuous unused",
        "not_shown",
        "import Mathlib\n"
        "def Hard (n : Nat) : Prop := ∃ k, n = k + 1 ∧ k = n\n"
        "lemma helper (n : Nat) (h : Hard n) : n = 7 := by\n"
        "  exfalso; obtain ⟨k, a, b⟩ := h; omega\n"
        "theorem t (n : Nat) (h : 2 < n) : 1 < n := by omega\n",
    ),
    (
        "helper vacuous under extra assumption",
        "not_shown",
        "import Mathlib\n"
        "def Hard (n : Nat) : Prop := ∃ k, n = k + 1 ∧ k = n\n"
        "lemma helper (n : Nat) (h : Hard n) : n = 7 := by\n"
        "  exfalso; obtain ⟨k, a, b⟩ := h; omega\n"
        "theorem t (n : Nat) (h : 2 < n) : ¬ Hard n ∨ 1 < n := Or.inl (fun hh => absurd (helper n hh) (by obtain ⟨k,a,b⟩ := hh; omega))\n",
    ),
    (
        "helper vacuous two levels",
        "contradictory",
        "import Mathlib\n"
        "def P (n : Nat) (f : Nat → Nat) : Prop := ∀ m, f m < f (m+n)\n"
        "theorem irr (f : Nat → Nat) (n : Nat) (h0 : n * n = 0) (h : P n f) : f 0 = 9 := by\n"
        "  exfalso\n"
        "  have hn : n = 0 := by simpa using h0\n"
        "  have := h 5\n"
        "  subst hn\n"
        "  exact lt_irrefl _ this\n"
        "theorem mid (f : Nat → Nat) (n : Nat) (h0 : n * n = 0) (h : P n f) : f 0 = 9 ∧ True := ⟨irr f n h0 h, trivial⟩\n"
        "theorem t (g : Nat → Nat) (h : P 0 g) : ∃ k, g 0 = k + 9 := ⟨0, by have := mid g 0 rfl h; simpa using this.1⟩\n",
    ),
    (
        "have before exfalso",
        "contradictory",
        "import Mathlib\n"
        "def P (f : Nat → Nat) : Prop := ∀ m, f m < f (m+0)\n"
        "theorem t (f : Nat → Nat) (h : P f) : f 0 = 9 := by\n"
        "  have h5 := h 5\n"
        "  have h6 : f 5 < f 5 := h5\n"
        "  exact absurd h6 (lt_irrefl _)\n",
    ),
    (
        "universe lemma",
        "contradictory",
        "import Mathlib\n"
        "universe u\n"
        "lemma e {α : Type u} (f : α → Empty) (a : α) : a = a ∧ (1:Nat) = 2 := (f a).elim\n"
        "theorem t {β : Type u} (f : β → Empty) (b : β) (h : b = b) : (3:Nat) = 3 ∧ b = b := ⟨rfl, (e f b).1⟩\n",
    ),
    (
        "bundled live",
        "not_shown",
        "import Mathlib\n"
        "structure Ctx where\n"
        "  n : Nat\n"
        "  pos : 0 < n\n"
        "theorem t (C : Ctx) : 0 < C.n + 1 := by omega\n",
    ),
    (
        "bundled nested",
        "not_shown",
        "import Mathlib\n"
        "structure In where\n"
        "  n : Nat\n"
        "  pos : 0 < n\n"
        "structure Ctx where\n"
        "  i : In\n"
        "theorem t (C : Ctx) : 0 < C.i.n + 1 := by omega\n",
    ),
    (
        "bundled dead",
        "contradictory",
        "import Mathlib\n"
        "structure Ctx where\n"
        "  n : Nat\n"
        "  pos : 0 < n\n"
        "  neg : n < 0\n"
        "theorem t (C : Ctx) : C.n = 5 := absurd C.neg (Nat.not_lt_zero _)\n",
    ),
    (
        "bundled dead, refutable conclusion",
        "contradictory",
        "import Mathlib\n"
        "structure Ctx where\n"
        "  n : Nat\n"
        "  neg : n < 0\n"
        "theorem t (C : Ctx) : C.n = C.n + 1 := absurd C.neg (Nat.not_lt_zero _)\n",
    ),
    (
        "data only struct",
        "not_applicable",
        "import Mathlib\n"
        "structure Ctx where\n"
        "  n : Nat\n"
        "  ok : True\n"
        "theorem t (C : Ctx) : C.n = C.n := rfl\n",
    ),
    (
        "Mathlib class",
        "not_applicable",
        "import Mathlib\n"
        "theorem t {G : Type*} [Group G] (a : G) : a * 1 = a := mul_one a\n",
    ),
    (
        "no Mathlib",
        "contradictory",
        "theorem t (n : Nat) (h : n < 0) : n = 4 := absurd h (Nat.not_lt_zero n)\n",
    ),
    (
        "local class",
        "not_shown",
        "import Mathlib\n"
        "class Ax (α : Type) where\n"
        "  f : α → α\n"
        "  inv : ∀ x, f (f x) = x\n"
        "theorem t {α : Type} [Ax α] (x : α) : Ax.f (Ax.f x) = x := Ax.inv x\n",
    ),
    (
        "name ambiguous",
        "unavailable",
        "import Mathlib\n"
        "theorem A.t (h : 1 = 2) : 3 = 4 := by omega\n"
        "theorem B.t (h : 1 = 1) : True := trivial\n",
    ),
]


@pytest.mark.parametrize(
    ("expected", "code"),
    [(expected, code) for _, expected, code in CASES],
    ids=[name for name, _, _ in CASES],
)
def test_hypothesis_check_on_real_lean(tmp_path, expected, code):
    path = tmp_path / "Probe.lean"
    path.write_bytes(_build_hypothesis_probe_source(code, "t", MARKER).encode("utf-8"))
    run = subprocess.run(
        ["lake", "env", "lean", str(path)], cwd=WORKSPACE, capture_output=True, timeout=600
    )
    output = (run.stdout + b"\n" + run.stderr).decode("utf-8", "replace")
    assert _parse_hypothesis_probe_output(run.returncode, output, MARKER).status == expected, output
