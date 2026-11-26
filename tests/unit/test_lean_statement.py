"""Where a Lean statement ends: the shared rule for scaffold signatures and outlines."""
import pytest

from backend.shared.lean_scaffold import parse_blocks
from backend.shared.lean_statement import find_statement_end, starts_proof_arms
from backend.shared.proof_outline import build_proof_outline


@pytest.mark.parametrize(
    ("code", "signature"),
    [
        (
            "theorem a (x y : Int) :\n    |x - y| = |y - x| := by\n  sorry",
            "theorem a (x y : Int) : |x - y| = |y - x|",
        ),
        (
            "theorem e : ∀ n : Nat, n + 0 = n\n  | 0 => by have h := Nat.add_zero 0; exact h\n  | n + 1 => rfl",
            "theorem e : ∀ n : Nat, n + 0 = n",
        ),
        (
            "theorem t (f : Nat → Int) (x : Int) :\n    ∀ n, |f n - x| ≤ 1 →\n"
            "    |(fun k => f k * 2) n| ≤ 2 ∧\n    True := by\n  sorry",
            "theorem t (f : Nat → Int) (x : Int) : ∀ n, |f n - x| ≤ 1 → |(fun k => f k * 2) n| ≤ 2 ∧ True",
        ),
        (
            "theorem m (n : Nat) : match n with\n  | 0 => True\n  | _ + 1 => n > 0\n  := by\n  sorry",
            "theorem m (n : Nat) : match n with | 0 => True | _ + 1 => n > 0",
        ),
        ("theorem l : let x := 5; x = 5 := by sorry", "theorem l : let x := 5; x = 5"),
        (
            "theorem l2 : let x : Nat := 5; x = 5 := by\n  sorry",
            "theorem l2 : let x : Nat := 5; x = 5",
        ),
        ("theorem q (x : Int) :\n    |x| ≥ 0 := fun h => h", "theorem q (x : Int) : |x| ≥ 0"),
        (
            "theorem z : ∀ n : Nat, n * 0 = 0\n  | 0 | 1 => rfl\n  | _ + 2 => rfl",
            "theorem z : ∀ n : Nat, n * 0 = 0",
        ),
        (
            "theorem w : ∀ p : Nat × Nat, p.1 + 0 = p.1\n  | ⟨a, b⟩ => rfl",
            "theorem w : ∀ p : Nat × Nat, p.1 + 0 = p.1",
        ),
        (
            "theorem o (x : Int) : 0 ≤ 1 ∧\n    |x| ≥ 0 ∧\n    1 ≤ 2 := by\n  sorry",
            "theorem o (x : Int) : 0 ≤ 1 ∧ |x| ≥ 0 ∧ 1 ≤ 2",
        ),
        ("theorem have_named : True := trivial", "theorem have_named : True"),
        (
            "theorem s : ∀ n : Nat, ∑ i ∈ Finset.range n with Even i, i ≤ n ^ 2\n"
            "  | 0 => by simp\n  | n + 1 => by sorry",
            "theorem s : ∀ n : Nat, ∑ i ∈ Finset.range n with Even i, i ≤ n ^ 2",
        ),
        (
            "theorem f : ∃ g : Nat → Nat, g = fun\n    | 0 => 1\n    | _ => 2 := ⟨_, rfl⟩",
            "theorem f : ∃ g : Nat → Nat, g = fun | 0 => 1 | _ => 2",
        ),
        (
            "theorem b (f : Real → Real) : StrictMono f ∨\n    |f 0| = f 0 ∧ f = fun x => x := by\n  sorry",
            "theorem b (f : Real → Real) : StrictMono f ∨ |f 0| = f 0 ∧ f = fun x => x",
        ),
        (
            "theorem i (p : Nat) [hp : Fact p.Prime] : letI := hp; (2 : ZMod p) ≠ 0 := by\n  sorry",
            "theorem i (p : Nat) [hp : Fact p.Prime] : letI := hp; (2 : ZMod p) ≠ 0",
        ),
        (
            "theorem h : haveI : NeZero 3 := ⟨by norm_num⟩; (0 : Fin 3) = 0 := by\n  sorry",
            "theorem h : haveI : NeZero 3 := ⟨by norm_num⟩; (0 : Fin 3) = 0",
        ),
        (
            "theorem g : ∀ n : Nat, (fun x => x) n = n\n  | 0 => rfl\n  | n + 1 => (fun _ => rfl) 0",
            "theorem g : ∀ n : Nat, (fun x => x) n = n",
        ),
        (
            "theorem k : ∀ n : Nat, n % 2 = 0 ∨ n % 2 = 1\n  | 0\n  | 1 => by decide\n  | n + 2 => by omega",
            "theorem k : ∀ n : Nat, n % 2 = 0 ∨ n % 2 = 1",
        ),
        (
            "theorem c : ∀ a b : Nat, a + b = b + a\n  | a,\n    b => Nat.add_comm a b",
            "theorem c : ∀ a b : Nat, a + b = b + a",
        ),
        (
            "theorem r : ∀ a b c : Nat, a + b + c = a + (b + c)\n  | a, b, c\n    => Nat.add_assoc a b c",
            "theorem r : ∀ a b c : Nat, a + b + c = a + (b + c)",
        ),
        (
            "theorem d (m : Option Nat) : (m >>= pure) = do\n    let x ← m\n    pure x := by\n  sorry",
            "theorem d (m : Option Nat) : (m >>= pure) = do let x ← m pure x",
        ),
        (
            "theorem d1 (m : Option Nat) : m = do let x ← m; pure x := by sorry",
            "theorem d1 (m : Option Nat) : m = do let x ← m; pure x",
        ),
        (
            "theorem n (n : Nat) : n ≤ 1 →\n    |(n : Int)| = match n with | 0 => 0 | _ => 1 := by\n  sorry",
            "theorem n (n : Nat) : n ≤ 1 → |(n : Int)| = match n with | 0 => 0 | _ => 1",
        ),
        (
            "theorem p (l : List Nat) : l.length =\n    l\n    |>.map id\n    |>.length := by\n  simp",
            "theorem p (l : List Nat) : l.length = l |>.map id |>.length",
        ),
        ("lemma u : ∀ n : Nat, n + 0 = n\n  |0 => rfl\n  |n+1 => rfl", "lemma u : ∀ n : Nat, n + 0 = n"),
        (
            "lemma v : ∀ p : Nat × Nat, p.1 ≤ p.1 + p.2\n  |⟨a, b⟩ => Nat.le_add_right a b",
            "lemma v : ∀ p : Nat × Nat, p.1 ≤ p.1 + p.2",
        ),
        ("lemma w2 : ∀ n : Nat, 0 ≤ n\n  |.zero => le_rfl\n  |_ => Nat.zero_le _", "lemma w2 : ∀ n : Nat, 0 ≤ n"),
        ("lemma y : ∀ n : Nat, n * 0 = 0\n  |0\n  |_ + 1 => rfl", "lemma y : ∀ n : Nat, n * 0 = 0"),
    ],
)
def test_statement_signature(code, signature):
    assert parse_blocks(code)[0].signature == signature


def test_proof_arms_start_with_a_bar_and_a_space():
    assert starts_proof_arms("theorem e : P", "  | 0 => by have h := x; exact h")
    assert starts_proof_arms("theorem e : P", "  | 0")
    assert starts_proof_arms("theorem e : ∑ i ∈ s with p i, f i ≤ 1", "  | 0 => rfl")
    assert not starts_proof_arms("theorem e : P ∧", "  |x| ≤ 1 := fun h => h")
    assert not starts_proof_arms("theorem e : P ∧", "  |(fun k => k) x| ≤ 1")
    assert not starts_proof_arms("theorem e : l =", "  |>.length")
    assert not starts_proof_arms("theorem e :", "  | x | = y")
    assert not starts_proof_arms("theorem e : match n with\n  | 0 => True", "  | _ => False")
    assert not starts_proof_arms("theorem e : f = fun", "  | 0 => 1")
    assert starts_proof_arms("inductive T", "  | a", constructors=True)


def test_where_ends_a_statement_only_when_allowed():
    text = "structure S where\n  x : Nat"
    assert find_statement_end(text)[1] == ""
    assert find_statement_end(text, allow_where=True) == (text.index("where"), "where")


def test_outline_of_arms_with_inline_have_keeps_the_statement_apart():
    code = (
        "theorem e : ∀ n : Nat, n + 0 = n\n"
        "  | 0 => by have h := Nat.add_zero 0; exact h\n"
        "  | n + 1 => by\n    simp\n    rfl\n"
    )
    text = build_proof_outline(code).text
    assert text.splitlines()[0] == "theorem e : ∀ n : Nat, n + 0 = n"
    assert "| n + 1 => by sorry  -- hidden" in text
