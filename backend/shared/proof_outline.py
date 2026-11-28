"""Outlines of verified Lean 4 proofs for model context.

A stored proof is often a long Lean file. Models mostly need its shape: which
declarations it proves, their statements, and how each proof goes at its first
step. An outline shows each theorem's statement and the first layer of its
tactic proof; every nested sub-proof is replaced by ``sorry  -- hidden``. The
outline is display text only: it is never sent to Lean, hashed, or stored.

When an outline cannot show everything within its character budget, it gives up
depth before declarations: lower-priority declarations fall back to their
statement alone, and only then are left out (and counted). The main theorem, and
for a master proof its solved steps, are always listed.

This module is pure: no model, storage, or retrieval calls.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

from backend.shared.lean_statement import (
    CLOSE_BRACKETS,
    OPEN_BRACKETS,
    find_statement_end,
    top_level_assign as _top_level_assign,
)

HIDDEN = "sorry  -- hidden"
# A non-master proof is outlined only when this saves at least this many characters
# and this share of its code; otherwise the full code is shown.
MIN_OUTLINE_SAVING_CHARS = 300
MIN_OUTLINE_SAVING_RATIO = 0.2
# Room kept for the closing "-- Not listed: ..." line.
NOT_LISTED_RESERVE_CHARS = 120
MAX_ITEMS_PER_DECLARATION = 12
MAX_LINE_CHARS = 160
MAX_HEADER_JOIN_LINES = 6
MAX_CALC_STEPS = 6
# Default outline budgets in characters. A declaration that cannot be shown one
# layer deep within the budget is shown as its statement alone.
INDIVIDUAL_OUTLINE_BUDGET_CHARS = 4000
MASTER_OUTLINE_BUDGET_CHARS = 8000

_OPEN_BRACKETS = OPEN_BRACKETS
_CLOSE_BRACKETS = CLOSE_BRACKETS
_THEOREM_KINDS = {"theorem", "lemma"}
_DEFINITION_KINDS = {"def", "abbrev", "instance"}
_VARIABLE_KINDS = {"variable", "variables"}
_TYPE_KINDS = {"structure", "class", "inductive"}
# First-layer steps whose statement may run over several lines before `:=`/`by`.
_JOINABLE_HEADS = {
    "have", "haveI", "obtain", "let", "letI", "set", "show", "suffices", "replace",
    "calc", "rcases", "match",
}
_COMMAND_LINE_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|partial|nonrec|local|scoped)\s+)*"
    r"(?P<kind>[a-z_]+)\b",
    re.MULTILINE,
)
_DEF_NAME_RE = re.compile(
    r"\b(?:theorem|lemma|def|abbrev|instance|structure|class|inductive)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_'.!?]*|«[^»]+»)"
)


def blank_comments(code: str, *, strings: bool = False) -> str:
    """Replace comments (and optionally string literals) with spaces.

    Every newline and every other character position is kept, so offsets in the
    result map one to one onto the original text.
    """
    out: list[str] = []
    index = 0
    length = len(code)
    depth = 0
    while index < length:
        char = code[index]
        if depth:
            if code.startswith("/-", index):
                depth += 1
                out.append("  ")
                index += 2
                continue
            if code.startswith("-/", index):
                depth -= 1
                out.append("  ")
                index += 2
                continue
            out.append("\n" if char == "\n" else " ")
            index += 1
            continue
        if code.startswith("/-", index):
            depth = 1
            out.append("  ")
            index += 2
            continue
        if code.startswith("--", index):
            end = code.find("\n", index)
            end = length if end < 0 else end
            out.append(" " * (end - index))
            index = end
            continue
        if strings and char == '"':
            end = index + 1
            while end < length and code[end] != '"':
                end += 2 if code[end] == "\\" else 1
            end = min(end + 1, length)
            out.append('"' + "".join("\n" if c == "\n" else " " for c in code[index + 1:end - 1]) + '"')
            index = end
            continue
        out.append(char)
        index += 1
    return "".join(out)[:length]


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def _clip(text: str, limit: int = MAX_LINE_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[: limit - 1].rstrip() + "…", True


def _bracket_depth(text: str, start: int = 0) -> int:
    depth = start
    for char in text:
        if char in _OPEN_BRACKETS:
            depth += 1
        elif char in _CLOSE_BRACKETS:
            depth = max(0, depth - 1)
    return depth


@dataclass(frozen=True)
class _Declaration:
    kind: str
    name: str
    header: str
    full: str
    deep: str
    deep_hides: bool
    floor: str
    order: int


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _first_word(text: str) -> str:
    match = re.match(r"\s*([^\s(\[{⟨:]+)", text)
    return match.group(1) if match else ""


def _render_item(display: list[str], structural: list[str]) -> tuple[str, bool]:
    """Render one first-layer step; returns (text, hides_anything)."""
    first = display[0].strip()
    nested = len([line for line in display[1:] if line.strip()])
    word = _first_word(structural[0])
    if nested == 0:
        text, clipped = _clip(_normalize(first))
        return text, clipped
    if word == "calc":
        return _render_calc(display, structural), True
    if word in _JOINABLE_HEADS or first.startswith("|"):
        depth = 0
        for position, line in enumerate(structural[:MAX_HEADER_JOIN_LINES]):
            depth = _bracket_depth(line, depth)
            ending = line.rstrip()
            if depth == 0 and (ending.endswith(":=") or ending.endswith(" by") or ending == "by"
                               or ending.endswith("=>")):
                header = _normalize(" ".join(part.strip() for part in display[: position + 1]))
                remaining = len([line for line in display[position + 1:] if line.strip()])
                if remaining == 0:
                    text, clipped = _clip(_normalize(" ".join(display)))
                    return text, clipped
                header, _ = _clip(header, MAX_LINE_CHARS - len(HIDDEN) - 1)
                return f"{header} {HIDDEN}", True
    ending = structural[0].rstrip()
    if ending.endswith(":=") or ending.endswith(" by") or ending.endswith("=>") or ending == "by":
        suffix = HIDDEN if word in _JOINABLE_HEADS or first.startswith("|") else (
            f"{HIDDEN} ({nested} line{'s' if nested != 1 else ''})"
        )
        header, _ = _clip(_normalize(first), MAX_LINE_CHARS - len(suffix) - 4)
        return f"{header} {suffix}", True
    head, _ = _clip(_normalize(first), MAX_LINE_CHARS - 24)
    return f"{head}  -- {nested} more line{'s' if nested != 1 else ''} hidden", True


def _calc_row(display_text: str, structural_text: str, prefix: str = "") -> str:
    position = _top_level_assign(structural_text)
    relation = display_text[:position] if position >= 0 else display_text
    relation, _ = _clip(_normalize(relation), MAX_LINE_CHARS - len(HIDDEN) - 12)
    return f"{prefix}{relation} := {HIDDEN}"


def _render_calc(display: list[str], structural: list[str]) -> str:
    """Show a calc chain's relations with each justification hidden."""
    pairs = [(disp, struct) for disp, struct in zip(display[1:], structural[1:]) if struct.strip()]
    first_display, first_structural = display[0].strip(), structural[0].strip()
    # `calc a = b := by` carries the first step on the calc line itself.
    inline_first = _top_level_assign(first_structural) >= 0
    rows = [_calc_row(first_display, first_structural) if inline_first else _normalize(first_display)]
    if not pairs:
        return rows[0]
    step_starts = [_indent(struct) for _, struct in pairs if struct.strip().startswith("_")]
    base = min(step_starts) if step_starts else min(_indent(struct) for _, struct in pairs)
    # Each step starts at the base indent; its relation may continue on deeper
    # lines up to the step's top-level `:=`. Deeper lines before the first step
    # belong to the first step's justification.
    steps: list[list[tuple[str, str]]] = []
    for disp, struct in pairs:
        if _indent(struct) <= base:
            steps.append([(disp, struct)])
        elif steps:
            steps[-1].append((disp, struct))
        elif not inline_first:
            steps.append([(disp, struct)])
    for step in steps[:MAX_CALC_STEPS]:
        rows.append(
            _calc_row(
                " ".join(disp.strip() for disp, _ in step),
                " ".join(struct.strip() for _, struct in step),
                "  ",
            )
        )
    hidden_steps = len(steps) - MAX_CALC_STEPS
    if hidden_steps > 0:
        rows.append(f"  -- {hidden_steps} more calc step{'s' if hidden_steps != 1 else ''} hidden")
    return "\n".join(rows)


def _group_items(display_lines: list[str], structural_lines: list[str]) -> list[tuple[list[str], list[str]]]:
    rows = [
        (display, structural)
        for display, structural in zip(display_lines, structural_lines)
        if structural.strip()
    ]
    if not rows:
        return []
    base = min(_indent(structural) for _, structural in rows)
    items: list[tuple[list[str], list[str]]] = []
    for display, structural in rows:
        if _indent(structural) <= base or not items:
            items.append(([display], [structural]))
        else:
            items[-1][0].append(display)
            items[-1][1].append(structural)
    return items


def _render_steps(display_lines: list[str], structural_lines: list[str]) -> tuple[list[str], bool]:
    items = _group_items(display_lines, structural_lines)
    rendered: list[str] = []
    hides = False
    for display, structural in items[:MAX_ITEMS_PER_DECLARATION]:
        text, item_hides = _render_item(display, structural)
        hides = hides or item_hides
        rendered.extend(f"  {row}" for row in text.split("\n"))
    extra = len(items) - MAX_ITEMS_PER_DECLARATION
    if extra > 0:
        rendered.append(f"  -- {extra} more step{'s' if extra != 1 else ''} hidden")
        hides = True
    return rendered, hides


def _render_body(display: str, structural: str, form: str) -> tuple[list[str], bool]:
    """Render a declaration body one layer deep; returns (lines, hides_anything)."""
    if form == ":=":
        display_body = display[2:]
        structural_body = structural[2:]
        stripped = structural_body.lstrip(" \t")
        lead = len(structural_body) - len(stripped)
        if stripped.startswith("by") and (len(stripped) == 2 or not (stripped[2].isalnum() or stripped[2] in "_'")):
            after_display = display_body[lead + 2:]
            after_structural = structural_body[lead + 2:]
            first_newline = after_structural.find("\n")
            same_line = after_structural if first_newline < 0 else after_structural[:first_newline]
            rows: list[str] = []
            hides = False
            if same_line.strip():
                text, clipped = _clip(_normalize(after_display[: len(same_line)]))
                rows.append(f"  {text}")
                hides = clipped
            if first_newline >= 0:
                steps, step_hides = _render_steps(
                    after_display[first_newline + 1:].split("\n"),
                    after_structural[first_newline + 1:].split("\n"),
                )
                rows.extend(steps)
                hides = hides or step_hides
            return [":= by", *rows], hides
        # Term-mode body.
        lines = [line for line in display_body.split("\n") if line.strip()]
        if not lines:
            return [":="], False
        first, clipped = _clip(_normalize(lines[0]))
        if len(lines) == 1:
            return [f":= {first}"], clipped
        return [f":= {first}", f"  -- {len(lines) - 1} more line{'s' if len(lines) != 2 else ''} hidden"], True
    if form in {"|", "where"}:
        steps, hides = _render_steps(display.split("\n"), structural.split("\n"))
        return (["where", *steps] if form == "where" else steps), hides
    return [], False


def _declaration_from_block(block, order: int) -> Optional[_Declaration]:
    kind = block.kind
    if kind not in _THEOREM_KINDS | _DEFINITION_KINDS | _TYPE_KINDS | _VARIABLE_KINDS | {"example"}:
        return None
    text = block.text
    display_all = blank_comments(text)
    structural_all = blank_comments(text, strings=True)
    match = next(
        (m for m in _COMMAND_LINE_RE.finditer(structural_all) if m.group("kind") == kind),
        None,
    )
    if not match:
        return None
    start = match.start("kind")
    if kind in _VARIABLE_KINDS:
        line, clipped = _clip(_normalize(display_all[start:]))
        return _Declaration(
            kind=kind, name="", header=line, full=text.strip(), deep=line,
            deep_hides=clipped, floor=line, order=order,
        )
    display = display_all[start:]
    structural = structural_all[start:]
    body_at, form = find_statement_end(
        structural, 0, constructors=kind == "inductive", allow_where=True
    )
    header = _normalize(display[:body_at])
    name = block.name
    if not name:
        name_match = _DEF_NAME_RE.search(structural)
        name = name_match.group("name") if name_match else ""
    full_code = text.strip()
    body_lines, body_hides = _render_body(display[body_at:], structural[body_at:], form)
    if kind in _THEOREM_KINDS or kind == "example":
        header_text = header
        if body_lines and body_lines[0].startswith(":="):
            deep = "\n".join([f"{header_text} {body_lines[0]}", *body_lines[1:]])
        else:
            deep = "\n".join([header_text, *body_lines])
        tactic = display[body_at + 2:].lstrip().startswith("by") if form == ":=" else False
        floor = f"{header_text} := by\n  {HIDDEN}" if tactic else f"{header_text} := {HIDDEN}"
    else:
        one_line = _normalize(display)
        if "\n" not in display.strip() and len(one_line) <= MAX_LINE_CHARS:
            deep, body_hides = one_line, False
        else:
            deep = f"{header} := …  -- hidden" if form == ":=" else f"{header}  -- body hidden"
            body_hides = True
        floor = deep
    return _Declaration(
        kind=kind,
        name=name,
        header=header,
        full=full_code,
        deep=deep,
        deep_hides=body_hides,
        floor=floor,
        order=order,
    )


@dataclass(frozen=True)
class ProofOutline:
    """A rendered outline and whether it hides any of the proof's Lean code."""

    text: str
    hides_anything: bool


def _name_matches(candidate: str, wanted: str) -> bool:
    wanted = (wanted or "").strip()
    if not wanted or not candidate:
        return False
    return candidate == wanted or candidate.rsplit(".", 1)[-1] == wanted.rsplit(".", 1)[-1]


@lru_cache(maxsize=512)
def _outline(
    lean_code: str,
    main_name: str,
    step_names: tuple[str, ...],
    step_parents: tuple[tuple[str, str], ...],
    master: bool,
    budget: int,
) -> ProofOutline:
    # Imported on use: the scaffold parser's imports reach the model router,
    # which imports this module's users.
    from backend.shared.lean_scaffold import parse_blocks

    declarations = [
        declaration
        for order, block in enumerate(parse_blocks(lean_code))
        if (declaration := _declaration_from_block(block, order)) is not None
    ]
    if not declarations:
        return ProofOutline(text="", hides_anything=bool((lean_code or "").strip()))
    provable = [d for d in declarations if d.kind in _THEOREM_KINDS]
    main = next((d for d in provable if _name_matches(d.name, main_name)), None)
    if main is None and provable:
        main = provable[-1]
    steps = set(step_names)
    if master and not steps:
        steps = {d.name for d in provable if d is not main}
    parents = dict(step_parents)

    def priority(declaration: _Declaration) -> tuple[int, int]:
        if declaration is main:
            return (0, 0)
        if declaration.kind in _VARIABLE_KINDS:
            # Statements refer to these variables; they are short.
            return (1, -1)
        if declaration.name in steps:
            return (1, declaration.order)
        if declaration.kind in _THEOREM_KINDS or declaration.kind == "example":
            return (2, -declaration.order)
        return (3, declaration.order)

    def labelled(declaration: _Declaration, text: str) -> str:
        if not master:
            return text
        if declaration is main:
            return f"-- master theorem\n{text}"
        if declaration.name in steps:
            parent = parents.get(declaration.name, "")
            note = f" (part of {parent})" if parent and parent != declaration.name else ""
            return f"-- solved step{note}\n{text}"
        return text

    ordered = sorted(declarations, key=priority)
    limit = budget - NOT_LISTED_RESERVE_CHARS if budget > 0 else 0
    chosen: dict[int, str] = {}
    deep_orders: set[int] = set()
    used = 0
    # First list declarations by their statement alone, in priority order; the
    # main theorem, and a master proof's steps, are always listed. Then give the
    # listed declarations their first proof layer while the budget allows, so
    # depth is given up before declarations are.
    for declaration in ordered:
        always = declaration is main or (master and declaration.name in steps)
        floor = labelled(declaration, declaration.floor)
        if budget <= 0 or always or used + len(floor) + 1 <= limit:
            chosen[declaration.order] = floor
            used += len(floor) + 1
    for declaration in ordered:
        if declaration.order not in chosen:
            continue
        deep = labelled(declaration, declaration.deep)
        extra = len(deep) - len(chosen[declaration.order])
        if budget <= 0 or used + extra <= limit:
            chosen[declaration.order] = deep
            deep_orders.add(declaration.order)
            used += extra
    hides = any(
        declaration.order not in chosen
        or (declaration.deep_hides if declaration.order in deep_orders else True)
        for declaration in declarations
    )
    lines = [chosen[d.order] for d in declarations if d.order in chosen]
    left_out_lemmas = sum(
        1 for d in declarations if d.order not in chosen and d.kind in _THEOREM_KINDS | {"example"}
    )
    left_out_definitions = sum(1 for d in declarations if d.order not in chosen) - left_out_lemmas
    if left_out_lemmas or left_out_definitions:
        lines.append(
            f"-- Not listed: {left_out_definitions} definitions and {left_out_lemmas} lemmas "
            f"({len(lean_code)} characters of Lean 4 in total)."
        )
    return ProofOutline(text="\n".join(lines), hides_anything=hides)


def build_proof_outline(
    lean_code: str,
    *,
    main_name: str = "",
    step_names: Iterable[str] = (),
    step_parents: Optional[dict[str, str]] = None,
    master: bool = False,
    budget_chars: Optional[int] = None,
) -> ProofOutline:
    """Outline a verified Lean file one tactic layer deep.

    ``budget_chars`` of None uses the default for the proof kind; 0 or less means
    no budget (every declaration one layer deep).
    """
    if budget_chars is None:
        budget_chars = MASTER_OUTLINE_BUDGET_CHARS if master else INDIVIDUAL_OUTLINE_BUDGET_CHARS
    return _outline(
        (lean_code or "").replace("\r\n", "\n"),
        str(main_name or "").strip(),
        tuple(str(name).strip() for name in step_names if str(name or "").strip()),
        tuple(sorted((step_parents or {}).items())),
        bool(master),
        int(budget_chars),
    )


def outline_or_full(
    lean_code: str,
    *,
    main_name: str = "",
    step_names: Iterable[str] = (),
    step_parents: Optional[dict[str, str]] = None,
    master: bool = False,
    budget_chars: Optional[int] = None,
) -> tuple[str, bool]:
    """Return (text, is_outline): the outline, or the full code when hiding gains too little.

    A proof whose outline hides nothing is shown in full. Any other master proof
    is outlined; another proof only when the outline saves enough.
    """
    code = (lean_code or "").strip()
    if not code:
        return "", False
    outline = build_proof_outline(
        code,
        main_name=main_name,
        step_names=step_names,
        step_parents=step_parents,
        master=master,
        budget_chars=budget_chars,
    )
    if not outline.hides_anything:
        return code, False
    saving = len(code) - len(outline.text)
    if not master and (
        saving < MIN_OUTLINE_SAVING_CHARS or saving < MIN_OUTLINE_SAVING_RATIO * len(code)
    ):
        return code, False
    if not outline.text:
        return code, False
    return outline.text, True
