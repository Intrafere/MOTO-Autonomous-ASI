"""Optional evidence references on Progressive Solution Path steps.

A step may cite outputs the run already stored. Every output type is one
registered ``EvidenceKind``; a new MOTO output needs one
``register_evidence_kind`` call and nothing else (prompts, review, storage and
the UI read the registry or the resolved records). The strength label always
comes from the stored item, never from the model: a reference that does not
resolve is dropped.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from .models import MAX_STEP_EVIDENCE, SolutionPlan, SolutionRoute, StepEvidence

logger = logging.getLogger(__name__)

CARRIED_PREFIX = "earlier:"
_REF_PATTERN = re.compile(r"^\s*([A-Za-z][A-Za-z0-9]{0,11})\s*:\s*([A-Za-z0-9_.#\-]{1,120})\s*$")
_MANUAL_MODES = frozenset({"aggregator", "compiler", "manual"})


@dataclass(frozen=True)
class EvidenceContext:
    """The run whose stored outputs a reference is checked against."""

    workflow_mode: str
    run_id: str

    @property
    def mode(self) -> str:
        mode = str(self.workflow_mode or "").strip().lower()
        if mode in {"autonomous", "leanoj"}:
            return mode
        return "manual"


@dataclass(frozen=True)
class ResolvedEvidence:
    """What MOTO found for one reference.

    ``verified`` means machine-checked (for example by Lean), never model-judged.
    """

    strength: str
    title: str = ""
    verified: bool = False
    item_id: str = ""


Resolver = Callable[[EvidenceContext, str], Awaitable[Optional[ResolvedEvidence]]]


@dataclass(frozen=True)
class EvidenceKind:
    """One citable output type.

    ``prefix`` is what models write before the colon, ``noun`` how prompts name
    the ID, and ``resolve`` returns ``None`` when the item is not a stored,
    model-visible output of the run.
    """

    kind: str
    prefix: str
    noun: str
    resolve: Resolver


_KINDS: dict[str, EvidenceKind] = {}


def register_evidence_kind(kind: EvidenceKind, *, replace: bool = False) -> None:
    key = kind.prefix.strip().upper()
    if not key or not key.isalnum():
        raise ValueError("an evidence prefix must be letters or digits")
    if key in _KINDS and not replace and _KINDS[key].kind != kind.kind:
        raise ValueError(f"evidence prefix {key} is already registered")
    _KINDS[key] = kind


def unregister_evidence_kind(prefix: str) -> None:
    _KINDS.pop(str(prefix or "").strip().upper(), None)


def evidence_kinds() -> tuple[EvidenceKind, ...]:
    return tuple(_KINDS.values())


def evidence_instruction() -> str:
    """One prompt sentence naming every registered kind."""
    kinds = evidence_kinds()
    if not kinds:
        return ""
    forms = ", ".join(f'"{kind.prefix}:<{kind.noun}>"' for kind in kinds)
    return (
        "A step may also list `evidence`: an array of IDs of stored items shown in "
        f"your context that back that step, written as {forms}. Evidence is optional; "
        "MOTO checks every ID, labels it from the stored item, and drops any it cannot find."
    )


def _parse(ref: str) -> Optional[tuple[EvidenceKind, str]]:
    match = _REF_PATTERN.match(str(ref or ""))
    if match is None:
        return None
    kind = _KINDS.get(match.group(1).upper())
    return (kind, match.group(2)) if kind is not None else None


async def resolve_ref(ref: str, context: EvidenceContext) -> Optional[StepEvidence]:
    """Return the checked record for one reference, or ``None``."""
    parsed = _parse(ref)
    if parsed is None:
        return None
    kind, item_id = parsed
    try:
        found = await kind.resolve(context, item_id)
    except Exception:
        logger.debug("Evidence reference %s could not be checked", kind.prefix, exc_info=True)
        return None
    if found is None:
        return None
    return StepEvidence(
        ref=f"{kind.prefix}:{found.item_id or item_id}",
        kind=kind.kind,
        strength=str(found.strength or "")[:80],
        title=" ".join(str(found.title or "").split())[:160],
        verified=bool(found.verified),
    )


async def resolve_route(
    route: SolutionRoute | None,
    context: EvidenceContext,
    *,
    trusted_plan: SolutionPlan | None = None,
) -> None:
    """Replace every step's evidence with records MOTO checked itself.

    Model-written labels are discarded. A record carried over from an earlier
    episode survives only when the current approved plan already holds that
    exact record on the same step.
    """
    if route is None:
        return
    trusted: dict[tuple[str, str], StepEvidence] = {}
    if trusted_plan is not None:
        for step in trusted_plan.route.steps:
            for item in step.evidence:
                if item.carried:
                    trusted[(step.step_id, item.ref)] = item
    for step in route.steps:
        checked: list[StepEvidence] = []
        seen: set[str] = set()
        for item in step.evidence:
            kept = trusted.get((step.step_id, item.ref))
            record = kept.model_copy() if kept is not None else await resolve_ref(item.ref, context)
            if record is None or record.ref in seen:
                continue
            seen.add(record.ref)
            checked.append(record)
            if len(checked) >= MAX_STEP_EVIDENCE:
                break
        step.evidence = checked


def mark_carried(route: SolutionRoute) -> None:
    """Mark a plan's evidence as belonging to an earlier episode's session.

    Later sessions reuse item IDs, so a carried reference is made uncitable.
    """
    for step in route.steps:
        for item in step.evidence:
            if not item.carried:
                item.carried = True
                item.ref = f"{CARRIED_PREFIX}{item.ref}"[:160]


# ---------------------------------------------------------------------------
# Built-in kinds. Stores are imported lazily so this module stays import-light.
# ---------------------------------------------------------------------------


_EPISODE_ID = re.compile(r"^ep(\d+)_(.+)$")


def _earlier_episode(context: EvidenceContext, item_id: str) -> Optional[tuple[str, str, Any]]:
    """Split a 24/7 Director ``ep<N>_<id>`` reference into (session id, plain id, director)."""
    match = _EPISODE_ID.match(item_id)
    if match is None or context.mode != "autonomous":
        return None
    from backend.autonomous.core.autonomous_director import autonomous_director

    for item in autonomous_director.earlier_episode_sessions():
        if int(item.get("episode") or 0) == int(match.group(1)):
            return str(item.get("session_id") or ""), match.group(2), autonomous_director
    return None


def _proof_strength(hypothesis_status: str) -> str:
    if hypothesis_status in {"contradictory", "reduces_to_solved"}:
        return "Lean-verified (hypotheses do not hold in the open case)"
    if hypothesis_status == "unverified":
        return "Lean-verified (conditional)"
    return "Lean-verified"


def _proof_evidence(record: Any) -> Optional[ResolvedEvidence]:
    if str(getattr(record, "live_context_status", "active") or "active") != "active":
        return None
    return ResolvedEvidence(
        strength=_proof_strength(str(getattr(record, "hypothesis_status", "") or "")),
        title=str(getattr(record, "theorem_name", "") or getattr(record, "theorem_statement", "") or ""),
        verified=True,
        item_id=str(getattr(record, "proof_id", "") or ""),
    )


async def _resolve_proof(context: EvidenceContext, item_id: str) -> Optional[ResolvedEvidence]:
    from backend.shared.master_proof_context import lookup_proof, proof_handle

    earlier = _earlier_episode(context, item_id)
    if earlier is not None:
        from backend.autonomous.memory import director_episode_archive

        detail = await director_episode_archive.proof_detail(earlier[0], earlier[1])
        if not detail:
            return None
        return ResolvedEvidence(
            strength=_proof_strength(str(detail.get("hypothesis_status") or "")),
            title=str(detail.get("theorem_name") or detail.get("theorem_statement") or ""),
            verified=True,
            item_id=item_id,
        )

    store = None
    if context.mode != "leanoj":
        from backend.autonomous.memory.proof_database import manual_proof_database, proof_database

        store = proof_database if context.mode == "autonomous" else manual_proof_database

    if item_id.startswith("pf_"):
        offered = lookup_proof(item_id)
        if offered is None:
            return None
        record = await store.get_proof(offered.proof_id) if store is not None and offered.proof_id else None
        # Sessions number their proofs alike, so the handle must match this
        # run's record before that record's label is used.
        if record is not None and proof_handle(str(getattr(record, "lean_code", "") or "")) == item_id:
            return _proof_evidence(record)
        # Only Lean-verified proofs are ever offered to models under a handle;
        # this one comes from proof history outside the run's own store.
        return ResolvedEvidence(
            strength="Lean-verified (proof history)",
            title=offered.theorem_name or offered.theorem_statement,
            verified=True,
            item_id=item_id,
        )

    if store is None:
        return None
    record = await store.get_proof(item_id)
    if record is None:
        # Short proofs are shown in full without an ID, so a theorem name also names one.
        matches = [
            proof for proof in await store.get_all_proofs()
            if str(getattr(proof, "theorem_name", "") or "") == item_id
        ]
        record = matches[0] if len(matches) == 1 else None
    return _proof_evidence(record) if record is not None else None


async def _resolve_paper(context: EvidenceContext, item_id: str) -> Optional[ResolvedEvidence]:
    if context.mode != "autonomous":
        return None
    earlier = _earlier_episode(context, item_id)
    if earlier is not None:
        from backend.autonomous.memory import director_episode_archive

        papers = await director_episode_archive.list_papers(earlier[0])
        metadata = next((paper for paper in papers if getattr(paper, "paper_id", "") == earlier[1]), None)
    else:
        from backend.autonomous.memory.paper_library import paper_library

        metadata = await paper_library.get_metadata(item_id, derive_metrics=False)
    status = str(getattr(metadata, "status", "") or "")
    if metadata is None or status not in {"complete", "in_progress"}:
        return None
    return ResolvedEvidence(
        strength="Written up in a paper" if status == "complete" else "Paper in progress",
        title=str(getattr(metadata, "title", "") or ""),
    )


async def _brainstorm_topic(context: EvidenceContext, topic_id: str) -> tuple[Any, Any]:
    """Return (store, metadata) for a topic of this session or an earlier episode."""
    earlier = _earlier_episode(context, topic_id)
    if earlier is not None:
        from backend.autonomous.memory import director_episode_archive

        path = director_episode_archive.session_dir(earlier[0])
        if path is None:
            return None, None
        store = director_episode_archive.brainstorm_store(path)
        return store, await store.get_metadata(earlier[1])
    from backend.autonomous.memory.brainstorm_memory import brainstorm_memory

    return brainstorm_memory, await brainstorm_memory.get_metadata(topic_id)


async def _resolve_brainstorm(context: EvidenceContext, item_id: str) -> Optional[ResolvedEvidence]:
    if context.mode != "autonomous":
        return None
    _, metadata = await _brainstorm_topic(context, item_id)
    if metadata is None or int(getattr(metadata, "submission_count", 0) or 0) <= 0:
        return None
    return ResolvedEvidence(
        strength="Validator-accepted brainstorm ideas",
        title=str(getattr(metadata, "topic_prompt", "") or ""),
    )


async def _resolve_submission(context: EvidenceContext, item_id: str) -> Optional[ResolvedEvidence]:
    topic_id, _, number = item_id.rpartition("#")
    if not number.isdigit():
        return None
    if context.mode == "manual":
        if topic_id:
            return None
        from backend.aggregator.memory.shared_training import shared_training_memory

        content = await shared_training_memory.get_submission_content(int(number))
        return ResolvedEvidence(strength="Validator-accepted idea", title=str(content)[:200]) if content else None
    if context.mode != "autonomous":
        return None
    if not topic_id:
        # A bare number means the brainstorm being worked on; it is stored with
        # its topic because every topic numbers its ideas from 1.
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        topic_id = str(getattr(autonomous_coordinator, "_current_topic_id", "") or "")
        tier = str(getattr(getattr(autonomous_coordinator, "_state", None), "current_tier", "") or "")
        if not topic_id or tier not in {"tier1_aggregation", "tier2_paper_writing"}:
            return None
    store, metadata = await _brainstorm_topic(context, topic_id)
    if store is None or metadata is None:
        return None
    target = _earlier_episode(context, topic_id)
    submissions = await store.get_submissions_list(target[1] if target else topic_id)
    content = next(
        (str(item.get("content") or "") for item in submissions if int(item.get("number") or 0) == int(number)),
        "",
    )
    if not content:
        return None
    return ResolvedEvidence(
        strength="Validator-accepted idea", title=content[:200], item_id=f"{topic_id}#{int(number)}"
    )


register_evidence_kind(EvidenceKind("proof", "F", "verified proof id or theorem name", _resolve_proof))
register_evidence_kind(EvidenceKind("paper", "P", "paper id", _resolve_paper))
register_evidence_kind(EvidenceKind("brainstorm", "B", "brainstorm topic id", _resolve_brainstorm))
register_evidence_kind(EvidenceKind("submission", "S", "accepted submission number", _resolve_submission))
