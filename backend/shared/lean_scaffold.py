"""Deterministic structure checks for Lean 4 master proof scaffolds.

A scaffold is one Lean file whose unproved obligations are top-level
``theorem``/``lemma`` declarations that still contain ``sorry``. These helpers
split a file into top-level declaration blocks, list open obligations, and
splice a replacement for one obligation. They never run Lean; Lean remains the
authority on whether a scaffold or a proof is accepted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from backend.shared.lean_proof_integrity import strip_lean_comments_and_strings
from backend.shared.lean_statement import find_statement_end

_NAME = r"(?:[A-Za-z_][A-Za-z0-9_'.!?]*|«[^»]+»)"
_MODIFIERS = (
    r"(?:(?:private|protected|noncomputable|unsafe|partial|nonrec|local|scoped)\s+)*"
)
_ATTRIBUTES = r"(?:@\[[^\]]*\]\s*)*"
_COMMAND_KEYWORDS = (
    "theorem|lemma|def|abbrev|instance|structure|class|inductive|example|axiom|"
    "opaque|constant|namespace|section|end|open|variable|variables|universe|"
    "universes|import|set_option|macro|macro_rules|syntax|notation|infix|infixl|"
    "infixr|prefix|postfix|attribute|mutual|elab|export|initialize|deriving"
)
_COMMAND_START_RE = re.compile(
    rf"^{_ATTRIBUTES}{_MODIFIERS}(?P<kind>{_COMMAND_KEYWORDS})\b"
)
_THEOREM_NAME_RE = re.compile(rf"\b(?:theorem|lemma)\s+(?P<name>{_NAME})")
_PREFIX_START_RE = re.compile(r"^(?:/-|--|@\[|#)")
# Same tokens the Lean client treats as placeholder proofs.
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z0-9_'])(?:sorry|admit)(?![A-Za-z0-9_'])")
_SORRY_WARNING_RE = re.compile(r":(\d+):\d+:\s*warning:[^\n]*\bsorry\b", re.IGNORECASE)
_PROVABLE_KINDS = {"theorem", "lemma", "example"}
_THEOREM_KINDS = {"theorem", "lemma"}


@dataclass(frozen=True)
class LeanBlock:
    """One top-level command of a Lean file, with any doc comment or attributes."""

    kind: str
    name: str
    signature: str
    text: str
    has_placeholder: bool
    start_line: int
    end_line: int

    @property
    def is_theorem(self) -> bool:
        return self.kind in _THEOREM_KINDS


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def _signature(stripped_block: str) -> str:
    """Return the theorem's statement: its header up to the body or proof arms."""
    match = re.search(r"\b(?:theorem|lemma)\b", stripped_block)
    if not match:
        return ""
    text = stripped_block[match.start():]
    end, _ = find_statement_end(text)
    return _normalize(text[:end])


def statement_without_name(signature: str, name: str) -> str:
    """What a signature states, without its ``theorem``/``lemma`` keyword and name.

    Two declarations that state the same thing under different names compare
    equal; whitespace differences are ignored.
    """
    text = _normalize(signature)
    match = re.match(rf"(?:theorem|lemma)\s+{re.escape(name)}(?![A-Za-z0-9_'.!?])", text)
    return _normalize(text[match.end():]) if match else text


def legacy_signature(block: LeanBlock) -> str:
    """The signature earlier builds stored for ``block``.

    Those builds ended a statement at any line starting with ``|``, cutting a
    statement whose line begins with an absolute value. Used only to recognize
    signatures saved in master proof state so they can be upgraded.
    """
    stripped = strip_lean_comments_and_strings(block.text)
    match = re.search(r"\b(?:theorem|lemma)\b", stripped)
    if not match:
        return ""
    text = stripped[match.start():]
    depth = 0
    for index, char in enumerate(text):
        if char in "([{⟨":
            depth += 1
        elif char in ")]}⟩":
            depth = max(0, depth - 1)
        elif depth == 0:
            if text.startswith(":=", index):
                return _normalize(text[:index])
            if char == "\n" and text[index + 1:].lstrip(" \t").startswith("|"):
                return _normalize(text[:index])
    return _normalize(text)


def upgraded_signature(saved: str, block: Optional[LeanBlock]) -> str:
    """Return ``block``'s current signature when ``saved`` is its old (legacy) form.

    Otherwise ``saved`` is returned unchanged, so a signature that never matched
    the declaration keeps failing the statement check as before.
    """
    if block is not None and saved and saved == legacy_signature(block):
        return block.signature
    return saved


def _build_block(lines: list[str], start_line: int) -> LeanBlock:
    text = "\n".join(lines)
    stripped = strip_lean_comments_and_strings(text)
    kind = ""
    for line in stripped.splitlines():
        match = _COMMAND_START_RE.match(line)
        if match:
            kind = match.group("kind")
            break
    name = ""
    signature = ""
    if kind in _THEOREM_KINDS:
        name_match = _THEOREM_NAME_RE.search(stripped)
        name = name_match.group("name") if name_match else ""
        signature = _signature(stripped)
    return LeanBlock(
        kind=kind,
        name=name,
        signature=signature,
        text=text,
        has_placeholder=bool(_PLACEHOLDER_RE.search(stripped)),
        start_line=start_line,
        end_line=start_line + len(lines) - 1,
    )


def _comment_depth_after(line: str, depth: int) -> int:
    """Block-comment nesting depth after one line, scanning left to right.

    A ``--`` starts a line comment only outside block comments, so a ``--`` inside
    ``/- a--b -/`` does not hide the comment's closing ``-/``.
    """
    index = 0
    while index < len(line):
        if depth == 0 and line.startswith("--", index):
            break
        if line.startswith("/-", index):
            depth += 1
            index += 2
        elif depth and line.startswith("-/", index):
            depth -= 1
            index += 2
        else:
            index += 1
    return depth


def parse_blocks(code: str) -> list[LeanBlock]:
    """Split Lean source into top-level command blocks, in file order."""
    lines = (code or "").replace("\r\n", "\n").split("\n")
    blocks: list[LeanBlock] = []
    current: list[str] = []
    current_start = 0
    prefix_only = False
    comment_depth = 0

    def flush() -> None:
        nonlocal current
        if current:
            blocks.append(_build_block(current, current_start))
        current = []

    for index, line in enumerate(lines):
        at_top_level = comment_depth == 0 and bool(line) and not line[0].isspace()
        if at_top_level:
            is_command = bool(_COMMAND_START_RE.match(line))
            is_prefix = not is_command and bool(_PREFIX_START_RE.match(line))
            if is_command:
                if current and prefix_only:
                    prefix_only = False
                else:
                    flush()
                    current_start = index
                    prefix_only = False
            elif is_prefix and not (current and prefix_only):
                flush()
                current_start = index
                prefix_only = True
        if not current:
            current_start = index
        current.append(line)
        comment_depth = _comment_depth_after(line, comment_depth)
    flush()
    return blocks


def open_obligations(code: str) -> list[LeanBlock]:
    """Return every top-level theorem/lemma that still contains a placeholder."""
    return [
        block
        for block in parse_blocks(code)
        if block.is_theorem and block.name and block.has_placeholder
    ]


def find_theorem(code: str, name: str) -> Optional[LeanBlock]:
    for block in parse_blocks(code):
        if block.is_theorem and block.name == name:
            return block
    return None


def resolve_theorem_name(code: str, name: str) -> str:
    """Return the name ``name`` is declared under in ``code``.

    A theorem written inside ``namespace A.B`` is declared by its short name, while
    a model may report it fully qualified (``A.B.thm``). When exactly one top-level
    theorem matches the qualified name's suffix, that declared name is returned;
    otherwise ``name`` is returned unchanged.
    """
    wanted = (name or "").strip()
    declared = [block.name for block in parse_blocks(code) if block.is_theorem and block.name]
    if not wanted or wanted in declared:
        return wanted
    matches = [item for item in declared if wanted.endswith("." + item)]
    return matches[0] if len(matches) == 1 else wanted


def scaffold_structure_problem(
    code: str,
    root_name: str,
    *,
    required_root_signature: str = "",
) -> str:
    """Return why ``code`` is not a usable scaffold, or an empty string."""
    if not (code or "").strip():
        return "SCAFFOLD REJECTED: no Lean 4 code was provided."
    blocks = parse_blocks(code)
    theorem_names = [block.name for block in blocks if block.is_theorem and block.name]
    duplicates = sorted({name for name in theorem_names if theorem_names.count(name) > 1})
    if duplicates:
        return (
            "SCAFFOLD REJECTED: top-level theorem/lemma names must be unique. "
            f"Duplicated: {', '.join(duplicates[:8])}."
        )
    stray = [block for block in blocks if block.has_placeholder and not (block.is_theorem and block.name)]
    if stray:
        return (
            "SCAFFOLD REJECTED: every `sorry` must be the proof of a named top-level "
            "`theorem` or `lemma` written at the start of a line. A placeholder was found "
            f"in another declaration near line {stray[0].start_line + 1}."
        )
    root = next((block for block in blocks if block.is_theorem and block.name == root_name), None)
    if root is None:
        return (
            f"SCAFFOLD REJECTED: the master theorem `{root_name}` was not found as a "
            "top-level `theorem` or `lemma` written at the start of a line."
        )
    provable = [block for block in blocks if block.kind in _PROVABLE_KINDS]
    if provable[-1] is not root:
        return (
            f"SCAFFOLD REJECTED: the master theorem `{root_name}` must be the last "
            "`theorem`/`lemma`/`example` in the file. Put every lemma and helper before it."
        )
    if required_root_signature and root.signature != required_root_signature:
        return (
            f"SCAFFOLD REJECTED: the statement of the master theorem `{root_name}` was "
            "changed. Its name and statement must stay exactly as they were:\n"
            f"{required_root_signature}"
        )
    return ""


def declarations_with_sorry_warning(checked_source: str, diagnostics: str) -> set[str]:
    """Names of theorems/lemmas whose own proof Lean reported as using `sorry`.

    Lean prints one positioned warning per declaration that elaborates with
    `sorry`, however the placeholder was written. Positions refer to the
    source Lean actually checked.
    """
    lines = {int(match.group(1)) for match in _SORRY_WARNING_RE.finditer(diagnostics or "")}
    if not lines:
        return set()
    return {
        block.name
        for block in parse_blocks(checked_source)
        if block.is_theorem
        and block.name
        and any(block.start_line + 1 <= line <= block.end_line + 1 for line in lines)
    }


def later_declarations_used(code: str, target: LeanBlock, replacement: str) -> list[str]:
    """Theorem/lemma names declared after ``target`` that ``replacement`` refers to.

    Lean resolves a name only if it is declared earlier in the file, so such a
    reference always fails there. Comments and strings are ignored, and a name
    reached only through a qualified path is not matched. A name the
    replacement also binds locally (``have``, ``intro``, ``fun``, ``obtain``,
    pattern names, ...) is left for Lean to judge, since there it may only
    refer to the local fact.
    """
    later = [
        block.name
        for block in parse_blocks(code)
        if block.is_theorem and block.name and block.start_line > target.end_line
    ]
    if not later:
        return []
    text = strip_lean_comments_and_strings(replacement or "")
    bound = " ".join(match.group(1) for match in _LOCAL_BINDER_RE.finditer(text))
    used = []
    for item in later:
        pattern = rf"(?<![A-Za-z0-9_'.!?]){re.escape(item)}(?![A-Za-z0-9_'!?])"
        if re.search(pattern, text) and not re.search(pattern, bound):
            used.append(item)
    return used


# Names introduced by a local binder: the text after the binder keyword up to
# the clause end (`:=`, `:`, `=>`, `↦`, `|` or the line end).
_LOCAL_BINDER_RE = re.compile(
    r"(?<![A-Za-z0-9_'.!?])(?:have|let|set|suffices|obtain|rcases|rintro|intros?|fun|λ|with)"
    r"(?![A-Za-z0-9_'!?])([^\n:=|↦]*?)(?=:=|:|=>|↦|\||\n|$)"
)


@dataclass(frozen=True)
class ObligationReplacement:
    """Result of planning the replacement of one open obligation."""

    problem: str = ""
    code: str = ""
    new_obligations: tuple[LeanBlock, ...] = ()
    # Scaffold blocks the reply repeated unchanged and that were left out.
    copied_blocks_removed: int = 0


_DECLARED_NAME_RE = re.compile(
    rf"\b(?:def|abbrev|instance|structure|class|inductive|opaque|axiom|constant)\s+(?P<name>{_NAME})"
)


def _comparable(block: LeanBlock) -> str:
    return _normalize(strip_lean_comments_and_strings(block.text))


def _declared_name(block: LeanBlock) -> str:
    if block.is_theorem:
        return block.name
    match = _DECLARED_NAME_RE.search(strip_lean_comments_and_strings(block.text))
    return match.group("name") if match else ""


def _without_scaffold_copies(code: str, target: LeanBlock, replacement: str) -> tuple[str, int, str]:
    """Drop scaffold blocks a reply repeats unchanged, as when it returns the whole file.

    Returns the remaining replacement text, how many blocks were dropped, and a
    problem when the reply rewrites another declaration already in the scaffold.
    Blocks are compared without comments; the obligation being replaced is never
    treated as a copy, and an import the scaffold lacks stays in the reply.
    """
    others = [block for block in parse_blocks(code) if block.start_line != target.start_line]
    remaining: dict[str, int] = {}
    for block in others:
        key = _comparable(block)
        if key:
            remaining[key] = remaining.get(key, 0) + 1
    kept: list[LeanBlock] = []
    removed = 0
    for block in parse_blocks(replacement or ""):
        key = _comparable(block)
        if key and remaining.get(key, 0) > 0:
            remaining[key] -= 1
            removed += 1
        else:
            kept.append(block)
    if not removed:
        return replacement, 0, ""
    scaffold_names = {_declared_name(block) for block in others} - {""}
    changed = [
        name
        for name in (_declared_name(block) for block in kept)
        if name and name != target.name and name in scaffold_names
    ]
    if changed:
        listed = ", ".join(f"`{name}`" for name in dict.fromkeys(changed))
        return replacement, removed, (
            f"SUBMISSION REJECTED: lean_code changes {listed}, already in the scaffold. Replace "
            f"only `{target.name}`: leave the scaffold's other declarations out or copy them "
            "unchanged. Use action \"change_scaffold\" to change them."
        )
    return "\n".join(block.text for block in kept), removed, ""


def plan_obligation_replacement(
    code: str,
    name: str,
    signature: str,
    replacement: str,
) -> ObligationReplacement:
    """Splice ``replacement`` over obligation ``name`` after structural checks.

    The replacement must restate ``name`` with the same statement and a
    placeholder-free proof. It may add helper declarations; new theorem/lemma
    helpers that contain a placeholder become new open obligations. It may not
    refer to a theorem/lemma declared below ``name``. A reply that repeats the
    whole scaffold is accepted: its unchanged copies of scaffold blocks are left
    out first.
    """
    target = find_theorem(code, name)
    if target is None:
        return ObligationReplacement(
            problem=f"SUBMISSION REJECTED: obligation `{name}` is no longer in the scaffold."
        )
    replacement, removed, copy_problem = _without_scaffold_copies(code, target, replacement)
    if copy_problem:
        return ObligationReplacement(problem=copy_problem, copied_blocks_removed=removed)
    new_blocks = parse_blocks(replacement or "")
    restated = [block for block in new_blocks if block.is_theorem and block.name == name]
    if len(restated) != 1:
        return ObligationReplacement(
            problem=(
                f"SUBMISSION REJECTED: lean_code must contain the declaration `{name}` "
                "exactly once as a top-level `theorem` or `lemma` written at the start of a line."
            )
        )
    if restated[0].signature != signature:
        return ObligationReplacement(
            problem=(
                f"SUBMISSION REJECTED: the statement of `{name}` was changed. Keep its name "
                f"and statement exactly:\n{signature}\n"
                "To change a statement, use action \"change_scaffold\"."
            )
        )
    if restated[0].has_placeholder:
        return ObligationReplacement(
            problem=(
                f"SUBMISSION REJECTED: the proof of `{name}` still contains `sorry`/`admit`. "
                f"Prove `{name}` itself without a placeholder; put any remaining gap in a new "
                "top-level helper `theorem`/`lemma` whose proof is `sorry`."
            )
        )
    if any(block.kind == "import" for block in new_blocks):
        return ObligationReplacement(
            problem=(
                "SUBMISSION REJECTED: lean_code replaces one declaration inside the scaffold "
                "and must not contain `import` lines. Use action \"change_scaffold\" to change imports."
            )
        )
    stray = [block for block in new_blocks if block.has_placeholder and not (block.is_theorem and block.name)]
    if stray:
        return ObligationReplacement(
            problem=(
                "SUBMISSION REJECTED: every `sorry` must be the proof of a named top-level "
                "`theorem` or `lemma` written at the start of a line."
            )
        )
    existing_names = {
        block.name
        for block in parse_blocks(code)
        if block.is_theorem and block.name and block.name != name
    }
    added_names = [block.name for block in new_blocks if block.is_theorem and block.name and block.name != name]
    clashes = sorted(
        {added for added in added_names if added in existing_names or added_names.count(added) > 1}
    )
    if clashes:
        return ObligationReplacement(
            problem=(
                "SUBMISSION REJECTED: new helper names must not repeat names already in the "
                f"scaffold: {', '.join(clashes[:8])}."
            )
        )
    later = later_declarations_used(code, target, replacement)
    if later:
        listed = ", ".join(f"`{item}`" for item in later[:5])
        return ObligationReplacement(
            problem=(
                f"SUBMISSION REJECTED: the proof uses {listed}, declared below `{name}` in the "
                "scaffold. Lean only accepts names declared earlier in the file, and a "
                f"declaration below `{name}` may itself depend on `{name}`, so using it here "
                f"would be circular. Use only Mathlib, declarations above `{name}`, or new "
                f"helpers you add before `{name}`."
            )
        )
    lines = code.replace("\r\n", "\n").split("\n")
    replacement_lines = (replacement or "").replace("\r\n", "\n").strip("\n").split("\n")
    spliced = lines[: target.start_line] + replacement_lines + [""] + lines[target.end_line + 1:]
    return ObligationReplacement(
        code="\n".join(spliced),
        copied_blocks_removed=removed,
        new_obligations=tuple(
            block for block in new_blocks if block.is_theorem and block.name != name and block.has_placeholder
        ),
    )
