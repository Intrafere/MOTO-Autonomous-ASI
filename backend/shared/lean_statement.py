"""Where a Lean 4 declaration's statement ends and its proof or body begins.

Shared by the master proof scaffold parser (whose statement signatures decide
whether a statement was changed) and the proof outline builder. The text passed
in must already have comments and string contents blanked out.

A statement ends at its top-level ``:=``, at the first line that begins proof
arms, or (when allowed) at a ``where``. Proof arms start with ``|`` (``| 0 => ...``,
``| 0``, ``|⟨a, b⟩ => ...``). A ``|`` line belongs to the statement instead when it
is ``|>`` or ``||``, or an absolute value (``|x - y| ≤ 1``) whose bar closes before
any ``=>``. So do the arms of a
``match`` or arm-style ``fun`` written in the statement. A ``:=`` that belongs to a
``let``/``have`` earlier on the same line (before any ``;``) does not end it either.

This module is pure and imports nothing from MOTO.
"""
from __future__ import annotations

OPEN_BRACKETS = "([{⟨⦃"
CLOSE_BRACKETS = ")]}⟩⦄"
# Words whose top-level ``:=`` later on the same line binds a value in the statement.
_BINDING_WORDS = ("let", "have", "letI", "haveI")
# Words that open a lambda; ``fun`` followed by arms runs to the statement's end.
_LAMBDA_WORDS = ("fun", "λ")


def _is_identifier_char(char: str) -> bool:
    return char.isalnum() or char in "_'.!?"


def _word_at(text: str, index: int, word: str) -> bool:
    """True when ``word`` stands alone at ``index`` (not part of a longer name)."""
    if index < 0 or not text.startswith(word, index):
        return False
    before = text[index - 1] if index > 0 else " "
    after = text[index + len(word)] if index + len(word) < len(text) else " "
    return not _is_identifier_char(before) and not _is_identifier_char(after)


def top_level_assign(text: str) -> int:
    """Offset of the first ``:=`` outside brackets in ``text``, or -1."""
    depth = 0
    for index, char in enumerate(text):
        if char in OPEN_BRACKETS:
            depth += 1
        elif char in CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(":=", index):
            return index
    return -1


def _top_level_word_positions(text: str, word: str) -> list[int]:
    depth = 0
    positions = []
    for index, char in enumerate(text):
        if char in OPEN_BRACKETS:
            depth += 1
        elif char in CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        elif depth == 0 and _word_at(text, index, word):
            positions.append(index)
    return positions


def _opens_arm_term(header: str) -> bool:
    """True when the header holds a top-level ``match`` or arm-style ``fun``.

    Either runs to the end of the statement, so later ``|`` lines are its arms.
    A ``with`` alone (``∑ i ∈ s with p i, f i``) does not count.
    """
    if _top_level_word_positions(header, "match"):
        return True
    for word in _LAMBDA_WORDS:
        for index in _top_level_word_positions(header, word):
            rest = header[index + len(word):].lstrip()
            if not rest or rest.startswith("|"):
                return True
    return False


def _is_absolute_value(stripped: str) -> bool:
    """True when a line starting ``|term`` closes that bar before any ``=>``.

    ``|x - y| ≤ 1`` closes its bar first; an arm written without a space
    (``|0 => rfl``, ``|⟨a, b⟩ => h``, a bare ``|0``) reaches ``=>`` or the line's
    end first.
    """
    depth = 0
    for index in range(1, len(stripped)):
        char = stripped[index]
        if char in OPEN_BRACKETS:
            depth += 1
        elif char in CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        elif depth == 0:
            if stripped.startswith("=>", index):
                return False
            if char == "|":
                return True
    return False


def starts_proof_arms(header: str, line: str, *, constructors: bool = False) -> bool:
    """True when ``line``, following ``header``, begins proof arms (or constructors).

    ``header`` is the declaration text before the line. A ``|`` line is not an
    arm when it continues the statement (``|>``, ``||``, or an absolute value
    ``|x| ...`` whose bar closes before any ``=>``); when the header ends in
    ``:``, ``with`` or ``fun``; or when the header holds a top-level ``match`` or
    arm-style ``fun`` (it runs to the statement's end).
    """
    stripped = line.lstrip(" \t")
    if not stripped.startswith("|"):
        return False
    if constructors:
        return True
    following = stripped[1:2]
    if following in (">", "|") or (following and not following.isspace() and _is_absolute_value(stripped)):
        return False
    before = header.rstrip()
    if before.endswith(":") or any(
        _word_at(before, len(before) - len(word), word) for word in ("with", "fun")
    ):
        return False
    return not _opens_arm_term(before)


def find_statement_end(
    text: str,
    start: int = 0,
    *,
    constructors: bool = False,
    allow_where: bool = False,
) -> tuple[int, str]:
    """Return (offset, form) where the statement starting at ``start`` ends.

    ``form`` is ``":="`` for an ordinary body, ``"|"`` for proof arms (or an
    inductive's constructors when ``constructors`` is set), ``"where"`` for
    structure-style fields when ``allow_where`` is set, or ``""`` when the text
    ends first (the offset is then ``len(text)``).
    """
    depth = 0
    # ``let``/``have`` words on the current line still waiting for their ``:=``.
    bindings = 0
    index = start
    while index < len(text):
        char = text[index]
        if char in OPEN_BRACKETS:
            depth += 1
        elif char in CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        elif depth == 0:
            if text.startswith(":=", index):
                if bindings:
                    bindings -= 1
                    index += 2
                    continue
                return index, ":="
            if any(_word_at(text, index, word) for word in _BINDING_WORDS):
                bindings += 1
            elif char == ";":
                bindings = 0
            elif char == "\n":
                bindings = 0
                end = text.find("\n", index + 1)
                line = text[index + 1:] if end < 0 else text[index + 1:end]
                if starts_proof_arms(text[start:index], line, constructors=constructors):
                    return index, "|"
            elif allow_where and _word_at(text, index, "where"):
                return index, "where"
        index += 1
    return len(text), ""
