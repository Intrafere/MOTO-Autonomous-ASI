"""Autonomous Director agent: snapshot, browse, decide, and verify a solved claim.

The Director reads a snapshot of everything the research produced. When the whole
research fits its context window, it is shown in full (direct injection first).
When it does not fit, the Director sees a map of every paper, brainstorm topic,
and proof by ID, and may browse: open items in full or search the research text,
for a few rounds, before it must decide. Opened items that would not fit are
replaced by retrieval excerpts from the same item.

A solved claim is tested by three model calls on different roles: the Director
writes the complete candidate solution, the Validator verifies it against every
requirement of the goal, and the Rigor & Proofs model tries to break it. MOTO's
code (not a model) decides whether those results pass.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.autonomous.agents.output_contract import (
    ContractFailurePacer,
    json_object,
    never_stop,
    optional_text,
    parse_with_contract_retry,
    report_model_output_contract_failure,
    require_bool,
    require_choice,
    require_string_list,
    require_text,
    response_text,
)
from backend.autonomous.core.autonomous_rag_manager import autonomous_rag_manager
from backend.autonomous.memory import director_episode_archive
from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
from backend.autonomous.memory.paper_library import paper_library
from backend.autonomous.memory.proof_database import is_live_context_active, proof_database
from backend.autonomous.prompts.director_prompts import (
    DIRECTOR_DECISIONS,
    DIRECTOR_ROUTE_CHANGES,
    REQUIREMENT_STATUSES,
    build_adversarial_messages,
    build_candidate_solution_messages,
    build_director_messages,
    build_goal_verifier_messages,
)
from backend.shared.api_client_manager import api_client_manager
from backend.shared.config import rag_config
from backend.shared.json_parser import (
    RETRY_CONTEXT_EMPTY_PLACEHOLDER,
    sanitize_model_output_for_retry_context,
)
from backend.shared.model_output_contract import ModelOutputContractError
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity
from backend.shared.utils import count_tokens
from backend.shared.wolfram_tool import WOLFRAM_USE_RESEARCH

logger = logging.getLogger(__name__)

DIRECTOR_ROLE_ID = "autonomous_director"
DIRECTOR_VERIFIER_ROLE_ID = "autonomous_director_verifier"
DIRECTOR_ADVERSARY_ROLE_ID = "autonomous_director_adversary"

MAX_BROWSE_ROUNDS = 3
MAX_EXPAND_ITEMS = 8
MAX_RETRIEVAL_QUERIES = 4
# Share of the Director's input budget that browsed items may use.
BROWSE_SHARE = 0.45
# Margin kept free when the prompt is assembled.
ASSEMBLY_MARGIN_TOKENS = 400
# Preview lengths in the research map (the full text is always one browse away).
ABSTRACT_PREVIEW_CHARS = 700
STATEMENT_PREVIEW_CHARS = 400
CANDIDATE_MAX_CHARS = 2_000_000
MIN_RETRIEVAL_TOKENS = 600

_DECIDE_SHAPE = (
    '{ "action": "decide", "decision": "continue_session|rescope_prompt|new_session|candidate_solved|'
    'wait_for_repair", "next_prompt": "string", "carry_forward": "string", "route_changes": [], '
    '"progress_assessment": "string", "reasoning": "string", "solution_path_update": "optional object" }  OR  { "action": "browse", '
    '"expand_items": ["P:id"], "retrieval_queries": ["text"], "reasoning": "string" }'
)
_VERIFIER_SHAPE = (
    '{ "requirements": [ { "requirement": "string", "status": "met|partially_met|unmet|conditional|'
    'proposed_only", "evidence": "string", "lean_proof_ids": [] } ], "goal_is_mathematical": false, '
    '"verdict": "solved|not_solved", "reasoning": "string" }'
)
_ADVERSARY_SHAPE = (
    '{ "refuted": false, "flaws": [ { "flaw": "string", "location": "string", "severity": "fatal|major" } ], '
    '"reasoning": "string" }'
)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class DirectorBrowseRequest:
    expand_items: List[str]
    retrieval_queries: List[str]
    reasoning: str


@dataclass
class DirectorDecision:
    decision: str
    next_prompt: str
    carry_forward: str
    route_changes: List[str]
    progress_assessment: str
    reasoning: str
    browsed_items: List[str] = field(default_factory=list)
    # Optional, separately handled Progressive Solution Path proposal; never part
    # of the decision itself.
    solution_path_update: Optional[Dict[str, Any]] = None

    def to_payload(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "next_prompt": self.next_prompt,
            "carry_forward": self.carry_forward,
            "route_changes": list(self.route_changes),
            "progress_assessment": self.progress_assessment,
            "reasoning": self.reasoning,
            "browsed_items": list(self.browsed_items),
        }


@dataclass
class GoalRequirement:
    requirement: str
    status: str
    evidence: str
    lean_proof_ids: List[str]


@dataclass
class GoalVerification:
    requirements: List[GoalRequirement]
    goal_is_mathematical: bool
    verdict: str
    reasoning: str

    def to_payload(self) -> Dict[str, Any]:
        return {
            "requirements": [
                {
                    "requirement": item.requirement,
                    "status": item.status,
                    "evidence": item.evidence,
                    "lean_proof_ids": list(item.lean_proof_ids),
                }
                for item in self.requirements
            ],
            "goal_is_mathematical": self.goal_is_mathematical,
            "verdict": self.verdict,
            "reasoning": self.reasoning,
        }


@dataclass
class AdversarialReview:
    refuted: bool
    flaws: List[Dict[str, str]]
    reasoning: str

    def to_payload(self) -> Dict[str, Any]:
        return {"refuted": self.refuted, "flaws": list(self.flaws), "reasoning": self.reasoning}


# ---------------------------------------------------------------------------
# Strict parsers
# ---------------------------------------------------------------------------


def parse_director_reply(
    data: Any, *, role: str, browse_allowed: bool, carry_forward_max_words: int = 0
) -> Any:
    """Return a ``DirectorBrowseRequest`` or a ``DirectorDecision``."""
    data = json_object(data, role=role)
    action = require_choice(data, "action", ("browse", "decide"), role=role, case_insensitive=True)
    reasoning = require_text(data, "reasoning", role=role)
    if action == "browse":
        if not browse_allowed:
            raise ModelOutputContractError(
                "No browse rounds are left, so the action must be decide",
                role=role,
                stage="variant",
                invalid_fields=("action",),
            )
        expand = require_string_list(data, "expand_items", role=role) if "expand_items" in data else []
        queries = require_string_list(data, "retrieval_queries", role=role) if "retrieval_queries" in data else []
        expand = [item.strip() for item in expand if item.strip()][:MAX_EXPAND_ITEMS]
        queries = [item.strip() for item in queries if item.strip()][:MAX_RETRIEVAL_QUERIES]
        if not expand and not queries:
            raise ModelOutputContractError(
                "A browse request needs at least one item to open or one search question",
                role=role,
                stage="variant",
                invalid_fields=("expand_items", "retrieval_queries"),
            )
        return DirectorBrowseRequest(expand_items=expand, retrieval_queries=queries, reasoning=reasoning)
    decision = require_choice(data, "decision", DIRECTOR_DECISIONS, role=role, case_insensitive=True)
    next_prompt = optional_text(data, "next_prompt", role=role)
    carry_forward = optional_text(data, "carry_forward", role=role)
    route_changes = require_string_list(data, "route_changes", role=role) if "route_changes" in data else []
    unknown = [item for item in route_changes if item not in DIRECTOR_ROUTE_CHANGES]
    if unknown:
        raise ModelOutputContractError(
            "route_changes contains a value that is not one of the allowed route changes",
            role=role,
            stage="invalid_value",
            invalid_fields=("route_changes",),
        )
    progress = require_text(data, "progress_assessment", role=role)
    if decision in {"rescope_prompt", "new_session"}:
        missing = tuple(key for key, value in (("next_prompt", next_prompt), ("carry_forward", carry_forward)) if not value)
        if missing:
            raise ModelOutputContractError(
                "rescope_prompt and new_session need a non-empty next_prompt and carry_forward",
                role=role,
                stage="variant",
                invalid_fields=missing,
            )
        if carry_forward_max_words and len(carry_forward.split()) > carry_forward_max_words:
            raise ModelOutputContractError(
                f"carry_forward is longer than the {carry_forward_max_words}-word limit",
                role=role,
                stage="invalid_value",
                invalid_fields=("carry_forward",),
            )
    else:
        next_prompt = ""
        carry_forward = ""
    return DirectorDecision(
        decision=decision,
        next_prompt=next_prompt,
        carry_forward=carry_forward,
        route_changes=list(dict.fromkeys(route_changes)),
        progress_assessment=progress,
        reasoning=reasoning,
        solution_path_update=next(
            (
                dict(data[key])
                for key in ("solution_path_update", "progressive_solution_path")
                if isinstance(data.get(key), dict)
            ),
            None,
        ),
    )


def parse_goal_verification(data: Any, *, role: str) -> GoalVerification:
    data = json_object(data, role=role)
    raw_requirements = data.get("requirements")
    if not isinstance(raw_requirements, list) or not raw_requirements:
        raise ModelOutputContractError(
            "requirements must be a non-empty list",
            role=role,
            stage="invalid_value",
            invalid_fields=("requirements",),
        )
    requirements: List[GoalRequirement] = []
    for item in raw_requirements:
        entry = json_object(item, role=role)
        requirements.append(GoalRequirement(
            requirement=require_text(entry, "requirement", role=role),
            status=require_choice(entry, "status", REQUIREMENT_STATUSES, role=role, case_insensitive=True),
            evidence=require_text(entry, "evidence", role=role),
            lean_proof_ids=(
                [value.strip() for value in require_string_list(entry, "lean_proof_ids", role=role) if value.strip()]
                if "lean_proof_ids" in entry
                else []
            ),
        ))
    return GoalVerification(
        requirements=requirements,
        goal_is_mathematical=require_bool(data, "goal_is_mathematical", role=role),
        verdict=require_choice(data, "verdict", ("solved", "not_solved"), role=role, case_insensitive=True),
        reasoning=require_text(data, "reasoning", role=role),
    )


def parse_adversarial_review(data: Any, *, role: str) -> AdversarialReview:
    data = json_object(data, role=role)
    refuted = require_bool(data, "refuted", role=role)
    raw_flaws = data.get("flaws", [])
    if not isinstance(raw_flaws, list):
        raise ModelOutputContractError(
            "flaws must be a list", role=role, stage="invalid_value", invalid_fields=("flaws",)
        )
    flaws: List[Dict[str, str]] = []
    for item in raw_flaws:
        entry = json_object(item, role=role)
        flaws.append({
            "flaw": require_text(entry, "flaw", role=role),
            "location": optional_text(entry, "location", role=role),
            "severity": require_choice(entry, "severity", ("fatal", "major"), role=role, case_insensitive=True),
        })
    if refuted and not flaws:
        raise ModelOutputContractError(
            "A refuted review must list at least one flaw",
            role=role,
            stage="variant",
            invalid_fields=("flaws",),
        )
    return AdversarialReview(refuted=refuted, flaws=flaws, reasoning=require_text(data, "reasoning", role=role))


# ---------------------------------------------------------------------------
# Research snapshot
# ---------------------------------------------------------------------------


@dataclass
class ResearchSnapshot:
    text: str
    full: bool
    paper_ids: List[str]
    topic_ids: List[str]
    proof_ids: List[str]
    counts: Dict[str, int]
    run_id: str = ""
    # Verified proofs from earlier episodes' sessions (statements only), by proof ID.
    earlier_proofs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Papers and brainstorm topics from earlier episodes' sessions, by episode-qualified ID.
    earlier_papers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    earlier_topics: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def _preview(text: str, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[:limit].rstrip() + " … [preview; open the item to read all of it]"


async def _tokens(text: str) -> int:
    return await asyncio.to_thread(count_tokens, text)


async def _proof_records(allow_proofs: bool, run_id: str) -> List[Any]:
    if not allow_proofs:
        return []
    try:
        records = await proof_database.get_all_proofs()
    except Exception:
        logger.debug("Director could not read the proof list", exc_info=True)
        return []
    return [
        record for record in records
        if is_live_context_active(record, run_id)
        and (not run_id or not record.run_id or record.run_id == run_id)
    ]


def _earlier_proof_map(earlier_proofs: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Earlier episodes' verified proofs by their episode-qualified ID (``ep<N>_<proof id>``).

    Each session numbers its proofs from proof_001, so earlier episodes' proofs carry
    an ID qualified by their episode and never collide with this session's own IDs.
    """
    result: Dict[str, Dict[str, Any]] = {}
    for item in earlier_proofs or ():
        if not isinstance(item, dict):
            continue
        proof_id = str(item.get("proof_id") or "").strip()
        if proof_id and proof_id not in result:
            result[proof_id] = item
    return result


def _earlier_proof_line(proof_id: str, item: Dict[str, Any], statement: str) -> str:
    return (
        f"[F:{proof_id}] LEAN 4 VERIFIED PROOF FROM EPISODE {item.get('episode') or '?'} "
        f"({item.get('novelty_tier') or 'unrated'}): {statement}"
    )


def _episode_item_id(episode: Any, item_id: str) -> str:
    """Earlier episodes' items carry their episode, like ``ep2_paper_003``: every session numbers from 1."""
    return f"ep{int(episode or 0)}_{item_id}"


async def _earlier_episode_items(
    earlier_episodes: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Papers and brainstorm topics of earlier episodes' sessions, oldest episode first."""
    papers: Dict[str, Dict[str, Any]] = {}
    topics: Dict[str, Dict[str, Any]] = {}
    for episode in earlier_episodes or ():
        if not isinstance(episode, dict):
            continue
        session_id = str(episode.get("session_id") or "")
        number = int(episode.get("episode") or 0)
        if not session_id:
            continue
        for paper in reversed(await director_episode_archive.list_papers(session_id)):
            papers[_episode_item_id(number, paper.paper_id)] = {
                "episode": number,
                "session_id": session_id,
                "item_id": paper.paper_id,
                "title": paper.title,
                "abstract": paper.abstract,
                "words": paper.total_word_count or 0,
            }
        for topic in reversed(await director_episode_archive.list_brainstorms(session_id)):
            topics[_episode_item_id(number, topic.topic_id)] = {
                "episode": number,
                "session_id": session_id,
                "item_id": topic.topic_id,
                "topic_prompt": topic.topic_prompt,
                "status": topic.status,
                "submission_count": topic.submission_count,
                "papers": len(topic.papers_generated or []),
            }
    return papers, topics


async def _earlier_text(kind: str, item: Dict[str, Any]) -> str:
    if kind == "P":
        return await director_episode_archive.paper_content(item["session_id"], item["item_id"]) or ""
    return await director_episode_archive.brainstorm_content(item["session_id"], item["item_id"]) or ""


async def build_research_snapshot(
    *,
    budget_tokens: int,
    allow_proofs: bool,
    run_id: str,
    current_topic_id: Optional[str],
    extra_blocks: Sequence[str] = (),
    earlier_proofs: Sequence[Dict[str, Any]] = (),
    earlier_episodes: Sequence[Dict[str, Any]] = (),
) -> ResearchSnapshot:
    """Everything the research produced, in full when it fits, otherwise as a browsable map.

    Earlier Director episodes' papers and brainstorms (their sessions are retired, not
    deleted) are part of it, under episode-qualified IDs.
    """
    papers = await paper_library.get_all_papers()
    topics = await brainstorm_memory.get_all_brainstorms()
    topics.sort(key=lambda item: item.topic_id != current_topic_id)
    proofs = await _proof_records(allow_proofs, run_id)
    earlier = _earlier_proof_map(earlier_proofs) if allow_proofs else {}
    earlier_papers, earlier_topics = await _earlier_episode_items(earlier_episodes)
    counts = {
        "papers": len(papers) + len(earlier_papers),
        "topics": len(topics) + len(earlier_topics),
        "proofs": len(proofs) + len(earlier),
    }
    header_blocks = [block for block in extra_blocks if block and block.strip()]
    ids = {
        "paper_ids": [paper.paper_id for paper in papers],
        "topic_ids": [topic.topic_id for topic in topics],
        "proof_ids": [record.proof_id for record in proofs],
        "counts": counts,
        "run_id": run_id,
        "earlier_proofs": earlier,
        "earlier_papers": earlier_papers,
        "earlier_topics": earlier_topics,
    }

    # 1. Full direct injection of everything, when it fits.
    full_parts: List[str] = list(header_blocks)
    for item_id, item in earlier_papers.items():
        content = await _earlier_text("P", item)
        full_parts.append(
            f"[P:{item_id}] PAPER FROM EPISODE {item['episode']}: {item['title']}\n{content or '(empty)'}"
        )
    for item_id, item in earlier_topics.items():
        content = await _earlier_text("B", item)
        full_parts.append(
            f"[B:{item_id}] BRAINSTORM TOPIC FROM EPISODE {item['episode']} ({item['status']}, "
            f"{item['submission_count']} accepted ideas): {item['topic_prompt']}\n{content or '(no accepted ideas yet)'}"
        )
    for paper in papers:
        content = await paper_library.get_paper_content(paper.paper_id, strip_proofs=True)
        full_parts.append(f"[P:{paper.paper_id}] PAPER: {paper.title}\n{content or '(empty)'}")
    for topic in topics:
        content = await brainstorm_memory.get_model_context_content(
            topic.topic_id, proof_database=proof_database, requesting_run_id=run_id
        )
        full_parts.append(
            f"[B:{topic.topic_id}] BRAINSTORM TOPIC ({topic.status}, {topic.submission_count} accepted ideas): "
            f"{topic.topic_prompt}\n{content or '(no accepted ideas yet)'}"
        )
    for record in proofs:
        full_parts.append(
            f"[F:{record.proof_id}] LEAN 4 VERIFIED PROOF ({record.novelty_tier}): {record.theorem_statement}"
        )
    for proof_id, item in earlier.items():
        full_parts.append(_earlier_proof_line(proof_id, item, str(item.get("statement") or "")))
    full_text = "\n\n".join(full_parts) or "(The research has produced nothing yet.)"
    if await _tokens(full_text) <= budget_tokens:
        return ResearchSnapshot(text=full_text, full=True, **ids)

    # 2. A map of everything by ID, with previews; full text is one browse away.
    note = (
        "NOTE: The research is larger than your context window, so it is shown as a map. Every item can be "
        "opened in full (expand_items) and the full research text can be searched (retrieval_queries)."
    )
    # Each section lists its entries oldest first (the current brainstorm topic stays
    # first), so a map that must shrink drops the oldest entries.
    # (title, entries, keep_first, omission note)
    sections: List[Tuple[str, List[str], bool, str]] = []
    if papers or earlier_papers:
        sections.append(("PAPERS (oldest first):", [
            f"[P:{item_id}] (episode {item['episode']}) {item['title']} ({item['words']} words)\n"
            f"    Abstract: {_preview(item['abstract'], ABSTRACT_PREVIEW_CHARS) or '(none)'}"
            for item_id, item in earlier_papers.items()
        ] + [
            f"[P:{paper.paper_id}] {paper.title} ({paper.total_word_count or 0} words)\n"
            f"    Abstract: {_preview(paper.abstract, ABSTRACT_PREVIEW_CHARS) or '(none)'}"
            for paper in reversed(papers)
        ], False, "older papers not listed here; search to find them"))
    if topics or earlier_topics:
        current = [topic for topic in topics if topic.topic_id == current_topic_id]
        others = [topic for topic in topics if topic.topic_id != current_topic_id]
        sections.append(("BRAINSTORM TOPICS (current topic first, then oldest first):", [
            f"[B:{topic.topic_id}] ({topic.status}, {topic.submission_count} accepted ideas, "
            f"{len(topic.papers_generated or [])} papers) {_preview(topic.topic_prompt, 500)}"
            for topic in current
        ] + [
            f"[B:{item_id}] (episode {item['episode']}, {item['status']}, {item['submission_count']} accepted ideas, "
            f"{item['papers']} papers) {_preview(item['topic_prompt'], 500)}"
            for item_id, item in earlier_topics.items()
        ] + [
            f"[B:{topic.topic_id}] ({topic.status}, {topic.submission_count} accepted ideas, "
            f"{len(topic.papers_generated or [])} papers) {_preview(topic.topic_prompt, 500)}"
            for topic in reversed(others)
        ], bool(current), "older topics not listed here; search to find them"))
    proof_entries = [
        _earlier_proof_line(proof_id, item, _preview(str(item.get("statement") or ""), STATEMENT_PREVIEW_CHARS))
        for proof_id, item in earlier.items()
    ] + [
        f"[F:{record.proof_id}] ({record.novelty_tier}) {_preview(record.theorem_statement, STATEMENT_PREVIEW_CHARS)}"
        for record in proofs
    ]
    if proof_entries:
        sections.append((
            "LEAN 4 VERIFIED PROOFS (statements, oldest first; checked exactly as written):",
            proof_entries,
            False,
            "older proofs not listed here",
        ))
    omitted = [0] * len(sections)

    def render() -> str:
        parts = list(header_blocks) + [note]
        for index, (title, entries, _, omission) in enumerate(sections):
            if not entries and not omitted[index]:
                continue
            lines = [title]
            if omitted[index]:
                lines.append(f"({omitted[index]} {omission})")
            lines.extend(entries)
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    # A map that is itself too large lists fewer whole entries of its longest section,
    # dropping the oldest first. Entries are never split, and the omitted count is exact.
    map_text = render()
    while await _tokens(map_text) > budget_tokens:
        candidates = [index for index, section in enumerate(sections) if section[1]]
        if not candidates:
            break
        longest = max(candidates, key=lambda index: sum(len(entry) for entry in sections[index][1]))
        title, entries, keep_first, omission = sections[longest]
        drop = max(1, len(entries) // 2)
        if keep_first and len(entries) > 1:
            keep = entries[:1] + entries[1 + min(drop, len(entries) - 1):]
        elif keep_first:
            keep = []
        else:
            keep = entries[drop:]
        omitted[longest] += len(entries) - len(keep)
        sections[longest] = (title, keep, keep_first and len(keep) > 0, omission)
        map_text = render()
    return ResearchSnapshot(text=map_text, full=False, **ids)


async def verified_proofs_block(
    allow_proofs: bool,
    run_id: str,
    budget_tokens: int,
    earlier_proofs: Sequence[Dict[str, Any]] = (),
) -> str:
    """Statements of the goal's verified proofs (this episode's and earlier ones'), for the verifier and adversary."""
    records = await _proof_records(allow_proofs, run_id)
    statements = [(record.proof_id, record.theorem_statement) for record in records]
    if allow_proofs:
        earlier = _earlier_proof_map(earlier_proofs)
        statements = [
            (proof_id, str(item.get("statement") or "")) for proof_id, item in earlier.items()
        ] + statements
    lines: List[str] = []
    used = 0
    for index, (proof_id, statement) in enumerate(statements):
        line = f"[{proof_id}] {statement}"
        tokens = await _tokens(line)
        if used + tokens > budget_tokens:
            lines.append(f"(further proofs not listed: {len(statements) - index})")
            break
        lines.append(line)
        used += tokens
    return "\n".join(lines)


async def known_proof_ids(
    allow_proofs: bool, run_id: str, earlier_proofs: Sequence[Dict[str, Any]] = ()
) -> set:
    """IDs of verified proofs a solution may cite: this episode's and earlier episodes'."""
    known = {record.proof_id for record in await _proof_records(allow_proofs, run_id)}
    if allow_proofs:
        known.update(_earlier_proof_map(earlier_proofs))
    return known


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def _context_overflow(role_id: str, model: str, prompt_tokens: int, limit: int, noun: str) -> ProviderContextLengthError:
    config = api_client_manager.get_role_config(role_id)
    return ProviderContextLengthError(
        f"The Autonomous Director's {noun} does not fit the model's context window "
        f"({prompt_tokens} tokens needed, {limit} available).",
        route=ProviderRouteIdentity(
            provider=getattr(config, "provider", "") if config else "",
            model=model,
            role_id=role_id,
        ),
        required_tokens=prompt_tokens,
    )


@dataclass
class RoleRoute:
    role_id: str
    model_id: str
    context_window: int
    max_output_tokens: int

    @property
    def max_input(self) -> int:
        return rag_config.get_available_input_tokens(self.context_window, self.max_output_tokens)


class DirectorAgent:
    """Runs the Director's model calls. Roles must be configured by the caller."""

    def __init__(self, director: RoleRoute, verifier: RoleRoute, adversary: RoleRoute) -> None:
        self.director = director
        self.verifier = verifier
        self.adversary = adversary
        self.sequence = 0
        self.should_stop: Callable[[], bool] = never_stop

    def _task_id(self, prefix: str) -> str:
        self.sequence += 1
        return f"{prefix}_{self.sequence:03d}"

    async def _call_json(
        self,
        route: RoleRoute,
        messages: List[dict],
        *,
        task_prefix: str,
        noun: str,
        shape: str,
        parser: Callable[[Any], Any],
    ) -> Any:
        prompt_text = "\n\n".join(str(message["content"]) for message in messages)
        tokens = await _tokens(prompt_text)
        if tokens > route.max_input:
            raise _context_overflow(route.role_id, route.model_id, tokens, route.max_input, noun)
        task_id = self._task_id(task_prefix)
        response = await api_client_manager.generate_completion(
            task_id=task_id,
            role_id=route.role_id,
            model=route.model_id,
            messages=messages,
            max_tokens=route.max_output_tokens,
        )
        return await parse_with_contract_retry(
            response_text(response),
            parser,
            prompt=prompt_text,
            task_id=task_id,
            role_id=route.role_id,
            model=route.model_id,
            context_window=route.context_window,
            max_output_tokens=route.max_output_tokens,
            response_noun=noun,
            response_shape=shape,
        )

    async def _with_contract_pacing(self, route: RoleRoute, outcome: str, call: Callable[[], Any]) -> Any:
        """Ask again after contract failures (paced, never capped) until a usable reply or Stop."""
        pacer = ContractFailurePacer(self.should_stop)
        while not self.should_stop():
            try:
                result = await call()
            except ModelOutputContractError as error:
                await report_model_output_contract_failure(route.role_id, error, model=route.model_id, outcome=outcome)
                await pacer.after_failure(route.role_id)
                continue
            pacer.reset()
            return result
        return None

    # --- browse ---------------------------------------------------------------------
    async def _open_items(
        self,
        request: DirectorBrowseRequest,
        snapshot: ResearchSnapshot,
        goal: str,
        budget_tokens: int,
    ) -> Tuple[List[str], List[str]]:
        """Return the opened material as whole labelled blocks, and what was opened."""
        blocks: List[str] = []
        opened: List[str] = []
        remaining = budget_tokens

        async def add(text: str) -> bool:
            nonlocal remaining
            tokens = await _tokens(text)
            if tokens > remaining:
                return False
            blocks.append(text)
            remaining -= tokens
            return True

        for raw in request.expand_items:
            kind, _, item_id = raw.partition(":")
            kind = kind.strip().upper()
            item_id = item_id.strip()
            if kind == "P" and item_id in snapshot.paper_ids:
                content = await paper_library.get_paper_content(item_id, strip_proofs=True)
                text = f"[P:{item_id}] FULL PAPER:\n{content or '(empty)'}"
                if not await add(text):
                    room = remaining - 50
                    if room >= MIN_RETRIEVAL_TOKENS:
                        excerpt, _ = await autonomous_rag_manager.get_reference_papers_context(
                            [item_id],
                            max_total_tokens=room,
                            query=goal,
                            include_outlines=False,
                            include_sources=[f"reference_paper_{item_id}"],
                        )
                        if not await add(f"[P:{item_id}] EXCERPTS (the full paper did not fit):\n{excerpt}"):
                            blocks.append(f"[P:{item_id}] not opened: its excerpts did not fit this round.")
                    else:
                        blocks.append(f"[P:{item_id}] not opened: no room left this round.")
                opened.append(raw)
            elif kind == "B" and item_id in snapshot.topic_ids:
                room = remaining - 50
                if room < MIN_RETRIEVAL_TOKENS:
                    blocks.append(f"[B:{item_id}] not opened: no room left this round.")
                    continue
                content, used_retrieval = await autonomous_rag_manager.get_brainstorm_context(
                    item_id,
                    room,
                    query=goal,
                    include_sources=[f"brainstorm_{item_id}"],
                    requesting_run_id=snapshot.run_id,
                )
                label = "EXCERPTS (the full brainstorm did not fit)" if used_retrieval else "FULL BRAINSTORM"
                if not await add(f"[B:{item_id}] {label}:\n{content or '(no accepted ideas)'}"):
                    blocks.append(f"[B:{item_id}] not opened: it did not fit this round.")
                opened.append(raw)
            elif kind in {"P", "B"} and item_id in (
                snapshot.earlier_papers if kind == "P" else snapshot.earlier_topics
            ):
                item = (snapshot.earlier_papers if kind == "P" else snapshot.earlier_topics)[item_id]
                noun = "PAPER" if kind == "P" else "BRAINSTORM"
                content = await _earlier_text(kind, item)
                text = f"[{kind}:{item_id}] FULL {noun} FROM EPISODE {item['episode']}:\n{content or '(empty)'}"
                if not await add(text):
                    room = remaining - 50
                    excerpt = ""
                    if room >= MIN_RETRIEVAL_TOKENS and content:
                        found = await autonomous_rag_manager.search_texts(
                            {f"{'paper' if kind == 'P' else 'brainstorm'}_{item_id}": content}, [goal], room
                        )
                        excerpt = found.get(goal, "")
                    if not excerpt or not await add(
                        f"[{kind}:{item_id}] EXCERPTS FROM EPISODE {item['episode']} "
                        f"(the full {noun.lower()} did not fit):\n{excerpt}"
                    ):
                        blocks.append(f"[{kind}:{item_id}] not opened: no room left this round.")
                opened.append(raw)
            elif kind == "F" and item_id in snapshot.earlier_proofs:
                item = snapshot.earlier_proofs[item_id]
                line = _earlier_proof_line(item_id, item, str(item.get("statement") or ""))
                detail = None
                session_id = str(item.get("session_id") or item.get("run_id") or "")
                if session_id and item.get("source_proof_id"):
                    detail = await director_episode_archive.proof_detail(session_id, str(item["source_proof_id"]))
                lean_code = str((detail or {}).get("lean_code") or "")
                if lean_code and await add(f"{line}\nLean code:\n{lean_code}"):
                    opened.append(raw)
                elif await add(
                    line + (
                        "\n(Lean code too large to show.)" if lean_code
                        else "\n(Verified in an earlier episode's session; its Lean code is kept there.)"
                    )
                ):
                    opened.append(raw)
                else:
                    blocks.append(f"[F:{item_id}] not opened: no room left this round.")
            elif kind == "F" and item_id in snapshot.proof_ids:
                record = await proof_database.get_proof(item_id)
                if record is None:
                    blocks.append(f"[F:{item_id}] could not be read.")
                    continue
                text = (
                    f"[F:{item_id}] LEAN 4 VERIFIED PROOF ({record.novelty_tier})\nStatement: {record.theorem_statement}\n"
                    f"Lean code:\n{record.lean_code}"
                )
                if not await add(text):
                    await add(f"[F:{item_id}] Statement: {record.theorem_statement}\n(Lean code too large to show.)")
                opened.append(raw)
            else:
                blocks.append(f"{raw}: not an item in the research map.")

        # Brainstorm searches of this round share one temporary index of every topic.
        brainstorm_results: Dict[str, str] = {}
        earlier_results: Dict[str, str] = {}
        earlier_items = [("P", item_id, item) for item_id, item in snapshot.earlier_papers.items()] + [
            ("B", item_id, item) for item_id, item in snapshot.earlier_topics.items()
        ]
        if request.retrieval_queries and earlier_items:
            per_query = (remaining - 50) // max(1, len(request.retrieval_queries))
            share = per_query // 3
            if share >= MIN_RETRIEVAL_TOKENS // 2:
                texts: Dict[str, str] = {}
                for kind, item_id, item in earlier_items:
                    content = await _earlier_text(kind, item)
                    if content:
                        texts[f"{'paper' if kind == 'P' else 'brainstorm'}_{item_id}"] = content
                earlier_results = await autonomous_rag_manager.search_texts(
                    texts, list(request.retrieval_queries), share
                )
        if request.retrieval_queries and snapshot.topic_ids:
            per_query = (remaining - 50) // max(1, len(request.retrieval_queries))
            share = per_query // 2 if snapshot.paper_ids else per_query
            if share >= MIN_RETRIEVAL_TOKENS // 2:
                brainstorm_results = await autonomous_rag_manager.search_brainstorms(
                    list(snapshot.topic_ids),
                    list(request.retrieval_queries),
                    share,
                    requesting_run_id=snapshot.run_id,
                )
        for query in request.retrieval_queries:
            room = remaining - 50
            if room < MIN_RETRIEVAL_TOKENS:
                blocks.append(f"Search \"{query}\": no room left this round.")
                break
            results: List[str] = []
            if snapshot.paper_ids:
                text, _ = await autonomous_rag_manager.get_reference_papers_context(
                    list(snapshot.paper_ids),
                    max_total_tokens=room // 2,
                    query=query,
                    include_outlines=False,
                    include_sources=[f"reference_paper_{paper_id}" for paper_id in snapshot.paper_ids],
                )
                if text.strip():
                    results.append(text)
            text = brainstorm_results.get(query, "")
            if text.strip():
                results.append(f"BRAINSTORM EXCERPTS:\n{text}")
            text = earlier_results.get(query, "")
            if text.strip():
                results.append(f"EXCERPTS FROM EARLIER EPISODES:\n{text}")
            if not await add(f"SEARCH \"{query}\":\n" + ("\n\n".join(results) or "(nothing found)")):
                blocks.append(f"Search \"{query}\": the results did not fit this round.")
            opened.append(f"search:{query}")
        return blocks, opened

    # --- decide ---------------------------------------------------------------------
    async def decide(
        self,
        *,
        goal: str,
        consultation_reason: str,
        episode_summary: str,
        history: str,
        feedback: Sequence[str],
        snapshot_builder: Callable[[int], Any],
        carry_forward_max_words: int,
    ) -> Optional[DirectorDecision]:
        """Browse as needed, then return one decision (None when stopped)."""
        route = self.director
        fixed = build_director_messages(
            original_goal=goal,
            consultation_reason=consultation_reason,
            episode_summary=episode_summary,
            history=history,
            snapshot="",
            browsed="",
            feedback=feedback,
            carry_forward_max_words=carry_forward_max_words,
            browse_rounds_left=MAX_BROWSE_ROUNDS,
        )
        fixed_tokens = await _tokens("\n\n".join(message["content"] for message in fixed))
        available = route.max_input - fixed_tokens - ASSEMBLY_MARGIN_TOKENS
        if available <= 0:
            raise _context_overflow(route.role_id, route.model_id, fixed_tokens, route.max_input, "decision prompt")
        snapshot: ResearchSnapshot = await snapshot_builder(available)
        browse_budget = int(available * BROWSE_SHARE) if not snapshot.full else 0
        snapshot_room = available - browse_budget
        if not snapshot.full and await _tokens(snapshot.text) > snapshot_room:
            snapshot = await snapshot_builder(snapshot_room)
        browsed_text = ""
        browsed_blocks: List[str] = []
        browsed_items: List[str] = []
        rounds_left = 0 if snapshot.full else MAX_BROWSE_ROUNDS

        while not self.should_stop():
            messages = build_director_messages(
                original_goal=goal,
                consultation_reason=consultation_reason,
                episode_summary=episode_summary,
                history=history,
                snapshot=snapshot.text,
                browsed=browsed_text,
                feedback=feedback,
                carry_forward_max_words=carry_forward_max_words,
                browse_rounds_left=rounds_left,
            )
            allow_browse = rounds_left > 0
            reply = await self._with_contract_pacing(
                route,
                "No direction was chosen; the Director asks again.",
                lambda: self._call_json(
                    route,
                    messages,
                    task_prefix="agg_sub1_director",
                    noun="Director decision",
                    shape=_DECIDE_SHAPE,
                    parser=lambda data: parse_director_reply(
                        data,
                        role=route.role_id,
                        browse_allowed=allow_browse,
                        carry_forward_max_words=carry_forward_max_words,
                    ),
                ),
            )
            if reply is None:
                return None
            if isinstance(reply, DirectorDecision):
                reply.browsed_items = browsed_items
                return reply
            rounds_left -= 1
            new_blocks, opened = await self._open_items(reply, snapshot, goal, browse_budget)
            browsed_items.extend(opened)
            browsed_blocks.extend(block for block in new_blocks if block.strip())
            browsed_text = "\n\n".join(browsed_blocks)
            # Earlier rounds' material gives way to newer material when it no longer fits,
            # one whole labelled block at a time (never a headless fragment of a block).
            while browsed_blocks and await _tokens(browsed_text) > browse_budget:
                browsed_blocks.pop(0)
                browsed_text = "\n\n".join(browsed_blocks)
        return None

    # --- candidate solution -----------------------------------------------------------
    async def write_candidate_solution(
        self,
        *,
        goal: str,
        director_assessment: str,
        results_builder: Callable[[int], Any],
    ) -> str:
        route = self.director
        fixed = build_candidate_solution_messages(goal, "", director_assessment=director_assessment)
        fixed_tokens = await _tokens("\n\n".join(message["content"] for message in fixed))
        budget = route.max_input - fixed_tokens - ASSEMBLY_MARGIN_TOKENS
        if budget <= 0:
            raise _context_overflow(route.role_id, route.model_id, fixed_tokens, route.max_input, "candidate solution")
        results = await results_builder(budget)
        messages = build_candidate_solution_messages(goal, results, director_assessment=director_assessment)
        prompt_tokens = await _tokens("\n\n".join(str(message["content"]) for message in messages))
        if prompt_tokens > route.max_input:
            raise _context_overflow(route.role_id, route.model_id, prompt_tokens, route.max_input, "candidate solution")
        for _attempt in range(2):  # one bounded retry when the model returns no text
            response = await api_client_manager.generate_completion(
                task_id=self._task_id("agg_sub1_director_solution"),
                role_id=route.role_id,
                model=route.model_id,
                messages=messages,
                max_tokens=route.max_output_tokens,
                _moto_wolfram_use=WOLFRAM_USE_RESEARCH,
            )
            text = sanitize_model_output_for_retry_context(
                response_text(response), max_chars=CANDIDATE_MAX_CHARS
            ).strip()
            if text and text != RETRY_CONTEXT_EMPTY_PLACEHOLDER:
                return text
        return ""

    # --- verification -----------------------------------------------------------------
    async def verify_goal(self, *, goal: str, solution: str, proofs_block: str) -> Optional[GoalVerification]:
        route = self.verifier
        messages = build_goal_verifier_messages(goal, solution, verified_proofs=proofs_block)
        return await self._with_contract_pacing(
            route,
            "The whole-goal verification could not be read; it is asked again.",
            lambda: self._call_json(
                route,
                messages,
                task_prefix="agg_val_director_verify",
                noun="whole-goal verification",
                shape=_VERIFIER_SHAPE,
                parser=lambda data: parse_goal_verification(data, role=route.role_id),
            ),
        )

    async def adversarial_check(self, *, goal: str, solution: str, proofs_block: str) -> Optional[AdversarialReview]:
        route = self.adversary
        messages = build_adversarial_messages(goal, solution, verified_proofs=proofs_block)
        return await self._with_contract_pacing(
            route,
            "The adversarial check could not be read; it is asked again.",
            lambda: self._call_json(
                route,
                messages,
                task_prefix="agg_sub1_director_adversary",
                noun="adversarial check",
                shape=_ADVERSARY_SHAPE,
                parser=lambda data: parse_adversarial_review(data, role=route.role_id),
            ),
        )


def evaluate_solved_bar(
    verification: Optional[GoalVerification],
    review: Optional[AdversarialReview],
    *,
    proofs_allowed: bool,
    known_proofs: set,
) -> Tuple[bool, List[str]]:
    """MOTO's deterministic check of the three-part "truly solved" bar."""
    reasons: List[str] = []
    if verification is None:
        return False, ["The whole-goal verification did not complete."]
    if verification.verdict != "solved":
        reasons.append("The verifier's verdict was not_solved.")
    for item in verification.requirements:
        if item.status != "met":
            reasons.append(f"Requirement not met ({item.status}): {item.requirement} - {item.evidence}")
    if proofs_allowed and verification.goal_is_mathematical:
        for item in verification.requirements:
            cited = [proof_id for proof_id in item.lean_proof_ids if proof_id in known_proofs]
            if not cited:
                reasons.append(
                    f"Mathematical requirement has no Lean 4 verified proof establishing it: {item.requirement}"
                )
    if review is None:
        reasons.append("The adversarial check did not complete.")
    elif review.refuted or review.flaws:
        for flaw in review.flaws:
            where = f" ({flaw['location']})" if flaw.get("location") else ""
            reasons.append(f"Adversarial check, {flaw['severity']}{where}: {flaw['flaw']}")
        if not review.flaws:
            reasons.append("The adversarial check refuted the solution.")
    return not reasons, reasons
