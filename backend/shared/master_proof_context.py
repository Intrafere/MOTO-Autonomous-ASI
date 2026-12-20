"""Model-context handling for verified proofs shown as outlines.

A stored proof is often a long Lean file. Injecting whole files crowds out
everything else, so a verified proof enters model context as its theorem
statement plus an *outline* (``proof_outline``): each declaration's statement and
the first layer of its proof, with nested sub-proofs hidden. A master proof's
outline is its *solved template*: its scaffold steps shown as proved. A short
proof whose outline would hide nothing is shown in full instead.

A model that needs hidden Lean code asks for it with a one-object JSON reply.
The shared router then runs an isolated review step in which the model sees the
expanded proof, chooses the declarations to carry forward, and receives its
original task again with those declarations added verbatim. When the review step
does not fit, other context makes room in a fixed order: Assistant memory, the
proofs list, papers, then brainstorms. Each is first moved to retrieval, and only
cut if the prompt still does not fit.

This module holds the pure pieces (outline entries, registry, request and review
contracts, fit planning). It performs no model, storage, or retrieval calls.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Literal, Optional

from backend.shared.json_parser import parse_json
from backend.shared.models import MasterProofStep, MasterProofSummary
from backend.shared.proof_outline import build_proof_outline, outline_or_full

PROOFS_BLOCK_START = "=== VERIFIED NOVEL MATHEMATICAL PROOFS (Lean 4 Verified) ==="
PROOFS_BLOCK_END = "=== END VERIFIED PROOFS ==="
# The router's Assistant memory block starts and ends with these lines. The end
# is the last sentence of that block's closing caveat: change both together, or
# Assistant memory stops making room for an expanded proof.
ASSISTANT_MEMORY_START = "OPTIONAL ASSISTANT MEMORY CONTEXT:"
ASSISTANT_MEMORY_END = "and they do not require mathematics or formal proof."
EXPANSION_REQUEST_KEY = "expand_proof"
DEFINITIONS_SELECTOR = "definitions"
EPHEMERAL_RAG_SOURCE_PREFIX = "master_proof_expansion_"
# Evidence kept for each context kind that is moved to retrieval; matches the
# shared allocator's RAG/evidence reserve.
RETRIEVAL_EVIDENCE_TOKENS = 5000
MAX_NOTES_CHARS = 1200
MAX_REGISTERED_PROOFS = 2048
MAX_NOTED_CONTEXT_PARTS = 24
MIN_NOTED_CONTEXT_CHARS = 200

ContextKind = Literal["assistant", "proofs", "papers", "brainstorms"]
# Order in which other context makes room for an expanded proof.
CONTEXT_DROP_ORDER: tuple[ContextKind, ...] = ("assistant", "proofs", "papers", "brainstorms")
_CONTEXT_LABELS: dict[str, str] = {
    "assistant": "Assistant memory",
    "proofs": "The verified proofs list",
    "papers": "Paper content",
    "brainstorms": "Brainstorm content",
}

_DEFINITION_KINDS = {"def", "abbrev", "structure", "class", "inductive", "instance"}
_DECLARATION_NAME_RE = re.compile(
    r"\b(?:theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_'.!?]*|«[^»]+»)"
)
_HANDLE_PATTERN = r"pf_[0-9a-f]{12}"
_HANDLE_RE = re.compile(rf"^{_HANDLE_PATTERN}$")


# ---------------------------------------------------------------------------
# Summary of how a master proof was built
# ---------------------------------------------------------------------------


MASTER_PROOF_KIND = "master_proof"
# Keys a proof-search record's metadata uses to mark a master proof and its outline.
SEARCH_METADATA_PROOF_KIND = "proof_kind"
SEARCH_METADATA_ROOT_NAME = "master_proof_root_name"
SEARCH_METADATA_STEP_NAMES = "master_proof_step_names"
MAX_SEARCH_METADATA_STEPS = 512


def master_proof_search_metadata(proof_kind: Any, summary: Any) -> dict[str, Any]:
    """Proof-search metadata naming a master proof's main theorem and solved steps.

    ``summary`` may be a ``MasterProofSummary`` or its dict form. Individual proofs
    get an empty mapping, so their search records are unchanged.
    """
    if str(proof_kind or "").strip() != MASTER_PROOF_KIND:
        return {}
    if isinstance(summary, dict):
        try:
            summary = MasterProofSummary.model_validate(summary)
        except Exception:
            summary = None
    if not isinstance(summary, MasterProofSummary):
        summary = None
    step_names = [step.name for step in (summary.steps if summary else []) if step.name]
    return {
        SEARCH_METADATA_PROOF_KIND: MASTER_PROOF_KIND,
        SEARCH_METADATA_ROOT_NAME: summary.root_theorem_name if summary else "",
        SEARCH_METADATA_STEP_NAMES: step_names[:MAX_SEARCH_METADATA_STEPS],
    }


def master_proof_outline_summary(root_name: str, step_names: Iterable[str]) -> Optional[MasterProofSummary]:
    """Rebuild the summary a solved template needs from its root and step names.

    Returns None when no step is named, so the template treats every lemma other
    than the main theorem as a step.
    """
    names = [str(name or "").strip() for name in step_names if str(name or "").strip()]
    if not names and not str(root_name or "").strip():
        return None
    return MasterProofSummary(
        root_theorem_name=str(root_name or "").strip(),
        steps=[MasterProofStep(name=name) for name in names],
    )


def summary_from_state_payload(payload: dict[str, Any]) -> MasterProofSummary:
    """Build the stored summary from a master proof state document.

    Step signatures saved by version 1 states, which could end at a line starting
    with an absolute value, are brought up to the current statement parsing.
    """
    nodes = payload.get("nodes") if isinstance(payload.get("nodes"), dict) else {}
    blocks: dict[str, Any] = {}
    if int(payload.get("version") or 1) < 2:
        from backend.shared.lean_scaffold import upgraded_signature

        blocks = {
            block.name: block
            for block in parse_blocks(str(payload.get("scaffold_code") or ""))
            if block.is_theorem and block.name
        }

    def signature(name: str, saved: str) -> str:
        return upgraded_signature(saved, blocks.get(name)) if blocks else saved

    steps = [
        MasterProofStep(
            name=str(node.get("name") or name),
            signature=signature(
                str(node.get("name") or name), str(node.get("signature") or "")
            ),
            parent=str(node.get("parent") or ""),
            depth=int(node.get("depth") or 0),
            failed_attempts=len(node.get("attempts") or []),
        )
        for name, node in nodes.items()
        if isinstance(node, dict)
    ]
    return MasterProofSummary(
        master_key=str(payload.get("master_key") or ""),
        root_theorem_name=str(payload.get("root_name") or ""),
        scaffold_revision=int(payload.get("scaffold_revision") or 0),
        total_attempts=int(payload.get("total_attempts") or 0),
        scaffold_failed_attempts=len(payload.get("scaffold_attempts") or []),
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Declarations and the solved template
# ---------------------------------------------------------------------------


def parse_blocks(lean_code: str) -> list[Any]:
    # Imported on use: the scaffold parser's own imports reach the model router,
    # which imports this module.
    from backend.shared.lean_scaffold import parse_blocks as _parse_blocks

    return _parse_blocks(lean_code)


@dataclass(frozen=True)
class LeanDeclaration:
    name: str
    kind: str
    text: str


def list_declarations(lean_code: str) -> list[LeanDeclaration]:
    """Return every named top-level declaration of a Lean file, in file order."""
    declarations: list[LeanDeclaration] = []
    for block in parse_blocks(lean_code):
        name = block.name
        if not name and block.kind in _DEFINITION_KINDS:
            match = _DECLARATION_NAME_RE.search(block.text)
            name = match.group("name") if match else ""
        if name:
            declarations.append(LeanDeclaration(name=name, kind=block.kind, text=block.text.strip()))
    return declarations


def _master_outline_args(summary: Optional[MasterProofSummary]) -> dict[str, Any]:
    steps = summary.steps if summary else []
    return {
        "main_name": summary.root_theorem_name if summary else "",
        "step_names": [step.name for step in steps if step.name],
        "step_parents": {step.name: step.parent for step in steps if step.name and step.parent},
        "master": True,
    }


def build_solved_template(
    lean_code: str, summary: Optional[MasterProofSummary], *, budget_chars: Optional[int] = None
) -> str:
    """Render a master proof's outline: its steps shown as solved, nested proofs hidden.

    ``budget_chars`` of None uses the default master outline budget; 0 or less
    outlines every declaration one layer deep.
    """
    return build_proof_outline(
        lean_code or "", budget_chars=budget_chars, **_master_outline_args(summary)
    ).text


def proof_outline_text(
    lean_code: str,
    *,
    theorem_name: str = "",
    proof_kind: str = "",
    summary: Optional[MasterProofSummary] = None,
) -> tuple[str, bool]:
    """Return (text, is_outline) for one proof shown in model context.

    A proof whose outline hides nothing is returned in full. Any other master
    proof is outlined; another proof only when its outline saves enough.
    """
    if str(proof_kind or "").strip() == MASTER_PROOF_KIND:
        return outline_or_full(lean_code, **_master_outline_args(summary))
    return outline_or_full(lean_code, main_name=theorem_name)


def select_declarations(lean_code: str, names: Iterable[str]) -> tuple[list[LeanDeclaration], list[str]]:
    """Resolve requested names to declarations; returns (found, unknown names)."""
    declarations = list_declarations(lean_code)
    by_name: dict[str, LeanDeclaration] = {}
    for declaration in declarations:
        by_name.setdefault(declaration.name, declaration)
    found: list[LeanDeclaration] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for raw in names:
        name = str(raw or "").strip().strip("`")
        if not name:
            continue
        if name.lower() == DEFINITIONS_SELECTOR:
            for declaration in declarations:
                if declaration.kind in _DEFINITION_KINDS and declaration.name not in seen:
                    seen.add(declaration.name)
                    found.append(declaration)
            continue
        declaration = by_name.get(name) or by_name.get(name.rsplit(".", 1)[-1])
        if declaration is None:
            unknown.append(name)
        elif declaration.name not in seen:
            seen.add(declaration.name)
            found.append(declaration)
    order = {declaration.name: index for index, declaration in enumerate(declarations)}
    found.sort(key=lambda declaration: order.get(declaration.name, 0))
    return found, unknown


# ---------------------------------------------------------------------------
# Registry of proofs currently offered to models for expansion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpandableProof:
    handle: str
    proof_id: str
    theorem_name: str
    theorem_statement: str
    lean_code: str
    proof_kind: str = "individual"


_REGISTRY: "OrderedDict[str, ExpandableProof]" = OrderedDict()
# Prompts are rendered both on the event loop and in worker threads.
_REGISTRY_LOCK = threading.Lock()


def proof_handle(lean_code: str) -> str:
    digest = hashlib.sha256((lean_code or "").encode("utf-8")).hexdigest()
    return f"pf_{digest[:12]}"


def register_proof(
    *,
    proof_id: str,
    theorem_name: str,
    theorem_statement: str,
    lean_code: str,
    proof_kind: str = "individual",
) -> str:
    """Make one proof expandable and return its prompt handle.

    The same code listed as a master proof somewhere keeps its master kind.
    """
    handle = proof_handle(lean_code)
    kind = MASTER_PROOF_KIND if proof_kind == MASTER_PROOF_KIND else "individual"
    with _REGISTRY_LOCK:
        existing = _REGISTRY.get(handle)
        if existing is not None and existing.proof_kind == MASTER_PROOF_KIND:
            kind = MASTER_PROOF_KIND
        _REGISTRY[handle] = ExpandableProof(
            handle=handle,
            proof_id=str(proof_id or "") or (existing.proof_id if existing else ""),
            theorem_name=str(theorem_name or "") or (existing.theorem_name if existing else ""),
            theorem_statement=str(theorem_statement or "")
            or (existing.theorem_statement if existing else ""),
            lean_code=lean_code or "",
            proof_kind=kind,
        )
        _REGISTRY.move_to_end(handle)
        while len(_REGISTRY) > MAX_REGISTERED_PROOFS:
            _REGISTRY.popitem(last=False)
    return handle


def lookup_proof(handle: str) -> Optional[ExpandableProof]:
    with _REGISTRY_LOCK:
        return _REGISTRY.get(str(handle or "").strip())


def clear_registered_proofs() -> None:
    with _REGISTRY_LOCK:
        _REGISTRY.clear()


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

_HIDDEN_CODE_EXPLANATION = (
    "Proofs below shown as an outline, or with their Lean 4 code hidden, are complete, "
    "Lean 4 verified proofs: `sorry  -- hidden`, lines ending in `hidden`, `…`, and "
    "`-- Not listed` only mark verified Lean 4 code left out of this prompt, never an "
    "unproved part."
)
PROOF_OUTLINE_NOTICE = (
    f"[{_HIDDEN_CODE_EXPLANATION} If, and only if, your task needs hidden Lean 4 code, reply "
    'with ONLY this JSON object and nothing else: {"expand_proof": "<pf_ id>"}, using the '
    "`pf_...` id shown in that proof's heading. To view just part of it, add "
    '"declarations": ["<declaration name>", ...]; the name "definitions" selects every '
    "definition. You will then review the expanded proof in a separate step, choose what to "
    "carry into your task, and receive this task again with it added.]"
)
# Replaces the notice where proofs cannot be expanded (closed offers).
PROOF_OUTLINE_CLOSED_NOTICE = f"[{_HIDDEN_CODE_EXPLANATION}]"


def outline_start_line(handle: str) -> str:
    return f"Outline of proof {handle}:"


def entry_end_marker(handle: str) -> str:
    return f"[end of proof {handle}]"


def render_proof_entry(
    *,
    heading: str,
    proof_id: str,
    theorem_name: str,
    theorem_statement: str,
    lean_code: str,
    proof_kind: str = "",
    summary: Optional[MasterProofSummary] = None,
    source_line: str = "",
    statement_in_heading: bool = True,
) -> tuple[list[str], bool]:
    """Render one verified proof for model context; returns (lines, offered).

    A proof whose outline hides Lean code is shown as that outline, registered,
    and offered for expansion. Otherwise its full code is shown and nothing is
    offered.
    """
    master = str(proof_kind or "").strip() == MASTER_PROOF_KIND
    text, is_outline = proof_outline_text(
        lean_code, theorem_name=theorem_name, proof_kind=proof_kind, summary=summary
    )
    statement = theorem_statement.strip()
    label = "MASTER PROOF, " if master else ""
    if not is_outline:
        lines = [f"{heading}: {statement}" if statement_in_heading and statement else heading]
        if source_line:
            lines.append(source_line)
        lines.extend(["Lean 4 Code:", text])
        return lines, False
    handle = register_proof(
        proof_id=proof_id,
        theorem_name=theorem_name,
        theorem_statement=theorem_statement,
        lean_code=lean_code,
        proof_kind=proof_kind,
    )
    lines = [
        f"{heading} ({label}id {handle}): {statement}"
        if statement_in_heading and statement
        else f"{heading} ({label}id {handle})"
    ]
    if source_line:
        lines.append(source_line)
    lines.extend([outline_start_line(handle), text, entry_end_marker(handle)])
    return lines, True


def offered_handles(text: str) -> list[str]:
    """Return the proof ids still offered for expansion in a prompt."""
    return list(dict.fromkeys(re.findall(rf"\[end of proof ({_HANDLE_PATTERN})\]", text or "")))


def apply_expansion_result(
    prompt: str, handle: str, result_text: str, *, keep_offer: bool = False
) -> str:
    """Attach an expansion result to its proof entry.

    The offer to expand that proof is withdrawn unless ``keep_offer`` is set.
    """
    marker = entry_end_marker(handle)
    if marker not in prompt:
        return prompt
    closed = (
        marker
        if keep_offer
        else f"[end of proof {handle}; its expansion was already used for this task]"
    )
    head, _, tail = prompt.partition(marker)
    if not keep_offer:
        # The same proof can be listed twice (the proofs list and Assistant
        # memory); its other entries close too, so it is not offered again.
        tail = tail.replace(marker, closed)
    return f"{head}{result_text.rstrip()}\n{closed}{tail}"


def withdraw_expansion_offers(prompt: str) -> str:
    """Close proof viewing for a prompt without making it any longer.

    Used when a task cannot take an expansion result: the notice becomes a shorter
    note that still explains hidden code, and every open entry marker is replaced
    by a closed one, so the model answers its task instead of asking again.
    """
    text = prompt.replace(PROOF_OUTLINE_NOTICE, PROOF_OUTLINE_CLOSED_NOTICE)
    for handle in offered_handles(text):
        text = text.replace(entry_end_marker(handle), f"[closed proof {handle}]")
    return text


def inline_full_proofs(prompt: str, fits: Callable[[str], bool]) -> str:
    """Show offered proofs in full for a call that cannot expand them (tool calls).

    Each offered individual proof's outline is replaced by its full Lean code
    while the prompt still fits, as such proofs were shown before outlines; an
    outline whose full code does not fit stays an outline. A master proof stays
    its solved template, since its full file would crowd out the later turns of
    the conversation. Every offer is then closed: such a call has no expansion step.
    """
    text = prompt
    for handle in offered_handles(prompt):
        target = lookup_proof(handle)
        if target is None or target.proof_kind == MASTER_PROOF_KIND:
            continue
        start = outline_start_line(handle)
        marker = entry_end_marker(handle)
        replacement = f"Lean 4 Code:\n{target.lean_code.strip()}\n[closed proof {handle}]"
        candidate = text
        search_from = 0
        # Every listing of the proof is inlined. Each outline is found backwards
        # from its own end marker, so a copied start line elsewhere is never used.
        while True:
            end = candidate.find(marker, search_from)
            if end < 0:
                break
            begin = candidate.rfind(start, 0, end)
            if begin < 0 or candidate.rfind("[end of proof ", begin, end) >= 0:
                search_from = end + len(marker)
                continue
            candidate = f"{candidate[:begin]}{replacement}{candidate[end + len(marker):]}"
            search_from = begin + len(replacement)
        if candidate != text and fits(candidate):
            text = candidate
    return withdraw_expansion_offers(text)


def format_carried_declarations(
    handle: str, declarations: list[LeanDeclaration], notes: str = "", omitted: int = 0
) -> str:
    if not declarations:
        text = (
            f"Expansion of {handle}: you reviewed its hidden Lean 4 code for this task and "
            "carried nothing forward."
        )
    else:
        body = "\n\n".join(declaration.text for declaration in declarations)
        text = (
            f"Expanded context from {handle} (verbatim Lean 4 declarations you chose to carry "
            f"forward for this task):\n{body}"
        )
    if omitted:
        text += (
            f"\n[{omitted} further chosen declaration(s) were left out because they do not fit "
            "this role's context.]"
        )
    if notes.strip():
        text += f"\nYour review note: {notes.strip()[:MAX_NOTES_CHARS]}"
    return text


def format_unviewable(handle: str, *, partial: bool) -> str:
    if partial:
        return (
            f"Expansion of {handle}: the requested declarations do not fit this role's context "
            "even after other context was removed, so nothing was added."
        )
    return (
        f"Expansion of {handle}: its full Lean 4 code does not fit this role's context even "
        "after other context was removed. You may still request specific declarations of it "
        'by name with {"expand_proof": "' + handle + '", "declarations": ["<name>", ...]}.'
    )


# ---------------------------------------------------------------------------
# Expansion request and review contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpansionRequest:
    handle: str
    declarations: tuple[str, ...] = ()


def parse_expansion_request(text: str) -> Optional[ExpansionRequest]:
    """Return the expansion request when a reply is nothing but that request."""
    if EXPANSION_REQUEST_KEY not in (text or ""):
        return None
    try:
        payload = parse_json(text)
    except Exception:
        return None
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    if not isinstance(payload, dict) or EXPANSION_REQUEST_KEY not in payload:
        return None
    if set(payload) - {EXPANSION_REQUEST_KEY, "declarations", "reason", "reasoning"}:
        # A real role answer that merely mentions the key is not an expansion request.
        return None
    handle = str(payload.get(EXPANSION_REQUEST_KEY) or "").strip()
    if not _HANDLE_RE.match(handle):
        return None
    raw = payload.get("declarations")
    names = raw if isinstance(raw, list) else ([raw] if isinstance(raw, str) and raw.strip() else [])
    return ExpansionRequest(
        handle=handle,
        declarations=tuple(str(name).strip() for name in names if str(name or "").strip()),
    )


@dataclass(frozen=True)
class ReviewSelection:
    keep: tuple[str, ...] = ()
    notes: str = ""


def parse_review_selection(text: str) -> ReviewSelection:
    """Parse the review step's reply; raises ValueError on a contract failure."""
    payload = parse_json(text)
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    if not isinstance(payload, dict) or "keep_declarations" not in payload:
        raise ValueError("review reply is missing keep_declarations")
    keep = payload.get("keep_declarations")
    if not isinstance(keep, list):
        raise ValueError("keep_declarations must be a list")
    return ReviewSelection(
        keep=tuple(str(name).strip() for name in keep if str(name or "").strip()),
        notes=str(payload.get("notes") or "").strip()[:MAX_NOTES_CHARS],
    )


REVIEW_JSON_REMINDER = (
    'Respond with ONLY this JSON object: {"keep_declarations": ["exact_declaration_name", ...], '
    '"notes": "optional short note on how the kept declarations help your task"}'
)


def build_review_prompt(*, handle: str, expanded_code: str, task_text: str, partial: bool) -> str:
    """Build the isolated review step shown after a model asks to expand a proof."""
    scope = "the declarations you requested from" if partial else "the full Lean 4 code of"
    return f"""PROOF EXPANSION REVIEW

You asked to view hidden Lean 4 code of the verified proof {handle} before answering your task. This is a separate review step. Below is {scope} that proof. Read it and choose which of its top-level declarations should be carried, verbatim, into your task's context. You will then receive your original task again with exactly those declarations added. Do not answer the original task in this step.

{REVIEW_JSON_REMINDER}

Rules:
- Use the exact names of top-level declarations that appear in the EXPANDED PROOF. Unknown names are ignored.
- Keep only what your task actually needs. An empty list is correct when the outline was already enough.
- The system copies kept declarations verbatim. Never retype Lean code in your reply.

YOUR ORIGINAL TASK (reference only; part of its context may have been moved to retrieval or removed to make room for the expanded proof):
<<<ORIGINAL TASK
{task_text}
ORIGINAL TASK>>>

EXPANDED PROOF {handle} (Lean 4 verified):
{expanded_code}

{REVIEW_JSON_REMINDER}
"""


# ---------------------------------------------------------------------------
# Context that may make room for an expanded proof
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextPart:
    kind: ContextKind
    text: str


_NOTED_PARTS: ContextVar[tuple[ContextPart, ...]] = ContextVar(
    "moto_proof_expansion_droppable_context", default=()
)


def note_context_part(kind: ContextKind, text: str) -> None:
    """Record direct paper or brainstorm context used by the current prompt.

    Prompt builders call this for text they inject verbatim. The record is only
    read if a model later expands a proof, to decide what can make room.
    """
    if kind not in CONTEXT_DROP_ORDER or not text or len(text) < MIN_NOTED_CONTEXT_CHARS:
        return
    parts = tuple(part for part in _NOTED_PARTS.get() if part.text != text)
    _NOTED_PARTS.set((*parts[-(MAX_NOTED_CONTEXT_PARTS - 1):], ContextPart(kind=kind, text=text)))


def noted_context_parts() -> tuple[ContextPart, ...]:
    return _NOTED_PARTS.get()


_SOURCE_TYPE_CONTEXT_KINDS: dict[str, ContextKind] = {"paper": "papers", "proof_set": "proofs"}


def kind_for_source_type(source_type: str) -> ContextKind:
    return _SOURCE_TYPE_CONTEXT_KINDS.get(str(source_type or "").strip().lower(), "brainstorms")


def assistant_memory_part(text: str) -> Optional[ContextPart]:
    """Return the router's Assistant memory block found in a prompt, if any.

    The router appends that block last, so the last start line is the real one.
    """
    start = (text or "").rfind(ASSISTANT_MEMORY_START)
    if start < 0:
        return None
    end = text.find(ASSISTANT_MEMORY_END, start)
    if end < 0:
        return None
    return ContextPart(kind="assistant", text=text[start:end + len(ASSISTANT_MEMORY_END)])


def proofs_list_part(text: str) -> Optional[ContextPart]:
    """Return the verified proofs list found in a prompt, if any."""
    start = (text or "").find(PROOFS_BLOCK_START)
    if start < 0:
        return None
    end = text.find(PROOFS_BLOCK_END, start)
    if end < 0:
        return None
    return ContextPart(kind="proofs", text=text[start:end + len(PROOFS_BLOCK_END)])


@dataclass
class ReviewFit:
    """Outcome of fitting a review prompt; ``prompt`` is None when nothing fits."""

    prompt: Optional[str]
    actions: list[str] = field(default_factory=list)


RetrieveEvidence = Callable[[ContextKind, str, int], Awaitable[str]]


def _moved_notice(kind: ContextKind, evidence: str) -> str:
    label = _CONTEXT_LABELS[kind]
    return (
        f"[{label} was moved to retrieval to make room for the expanded proof. "
        f"Most relevant excerpts:]\n{evidence}"
    )


def context_cut_notice(kind: ContextKind) -> str:
    return f"[{_CONTEXT_LABELS[kind]} was removed to make room for the expanded proof.]"


async def fit_review_prompt(
    *,
    task_text: str,
    parts: Iterable[ContextPart],
    build: Callable[[str], str],
    fits: Callable[[str], bool],
    count_tokens: Callable[[str], int],
    retrieve: RetrieveEvidence,
) -> ReviewFit:
    """Fit the review step, making room in the fixed Assistant memory → proofs → papers → brainstorms order.

    Every kind is first moved to retrieval, in order, until the prompt fits. Only
    if it still does not fit are the retrieved excerpts cut, in the same order.
    """
    result = ReviewFit(prompt=None)

    async def prompt_fits(candidate: str) -> bool:
        # Counting a large prompt is CPU work; keep it off the event loop.
        return await asyncio.to_thread(fits, candidate)

    prompt = build(task_text)
    if await prompt_fits(prompt):
        result.prompt = prompt
        return result

    present: dict[str, list[ContextPart]] = {kind: [] for kind in CONTEXT_DROP_ORDER}
    for part in parts:
        if part.kind in present and part.text and part.text in task_text:
            if all(part.text != other.text for other in present[part.kind]):
                present[part.kind].append(part)

    # Nothing can fit if the prompt overflows even with all of this context cut.
    bare = task_text
    for kind in CONTEXT_DROP_ORDER:
        for index, part in enumerate(present[kind]):
            bare = bare.replace(part.text, context_cut_notice(kind) if index == 0 else "", 1)
    if not await prompt_fits(build(bare)):
        return result

    current = task_text
    moved: dict[str, str] = {}
    for kind in CONTEXT_DROP_ORDER:
        kind_parts = present[kind]
        if not kind_parts:
            continue
        combined = "\n\n".join(part.text for part in kind_parts)
        budget = min(RETRIEVAL_EVIDENCE_TOKENS, await asyncio.to_thread(count_tokens, combined))
        evidence = (await retrieve(kind, combined, budget)).strip() if budget > 0 else ""
        notice = _moved_notice(kind, evidence) if evidence else context_cut_notice(kind)
        for index, part in enumerate(kind_parts):
            current = current.replace(part.text, notice if index == 0 else "", 1)
        if evidence:
            moved[kind] = notice
            result.actions.append(f"{kind}:retrieval")
        else:
            result.actions.append(f"{kind}:cut")
        prompt = build(current)
        if await prompt_fits(prompt):
            result.prompt = prompt
            return result

    for kind in CONTEXT_DROP_ORDER:
        notice = moved.get(kind)
        if not notice:
            continue
        current = current.replace(notice, context_cut_notice(kind), 1)
        result.actions[result.actions.index(f"{kind}:retrieval")] = f"{kind}:cut"
        prompt = build(current)
        if await prompt_fits(prompt):
            result.prompt = prompt
            return result
    return result
