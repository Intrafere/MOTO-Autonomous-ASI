"""Models for non-blocking Assistant proof-support retrieval."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from backend.shared.master_proof_context import (
    MASTER_PROOF_KIND,
    PROOF_OUTLINE_NOTICE,
    SEARCH_METADATA_PROOF_KIND,
    SEARCH_METADATA_ROOT_NAME,
    SEARCH_METADATA_STEP_NAMES,
    entry_end_marker,
    master_proof_outline_summary,
    outline_start_line,
    proof_outline_text,
    register_proof,
)
from backend.shared.proof_search.models import ProofSearchCorpus, UnifiedProofSearchRecord


AssistantWorkflowMode = Literal[
    "aggregator",
    "compiler",
    "autonomous",
    "leanoj",
    "manual_proof_check",
]
AssistantTargetKind = Literal[
    "brainstorm_context",
    "writing_context",
    "outline_context",
    "reference_selection_context",
    "topic_context",
    "title_context",
    "completion_review_context",
    "path_context",
    "semantic_review_context",
    "final_answer_context",
    "proof_candidate",
    "lean_error",
    "theorem_discovery",
    "master_proof",
    "final_solver",
    "paper_claim",
]
AssistantFreshness = Literal["fresh", "cached", "stale-but-best-known"]
AssistantSelectionMode = Literal[
    "assistant_llm",
    "cached",
    "stale-but-best-known",
    "no_candidates",
    "unavailable",
    "cached_oauth_cooldown",
    "deterministic_oauth_cooldown",
]
ASSISTANT_PROOF_PACK_SCHEMA_VERSION = "moto.assistant_proof_pack.v4"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AssistantTargetSnapshot(BaseModel):
    """A fast-moving memory-support target observed from the parent workflow."""

    workflow_mode: AssistantWorkflowMode
    target_kind: AssistantTargetKind
    workflow_phase: str = ""
    active_mode: str = ""
    user_prompt: str = ""
    current_prompt_or_topic: str = ""
    current_submission_or_draft: str = ""
    accepted_memory_summary: str = ""
    writing_goal: str = ""
    outline_summary: str = ""
    paper_or_proof_draft_summary: str = ""
    recent_activity_summary: str = ""
    source_titles: list[str] = Field(default_factory=list)
    target_statement: str = ""
    lean_template: str = ""
    formal_sketch: str = ""
    lean_error: str = ""
    rejection_feedback: str = ""
    proof_attempt_feedback: str = ""
    accepted_solver_summary: str = ""
    source_title: str = ""
    source_type: str = ""
    source_id: str = ""
    run_id: str = ""
    dependency_names: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    target_hash: str = ""
    created_at: str = Field(default_factory=_now_iso)

    def stable_hash(self) -> str:
        if self.target_hash:
            return self.target_hash
        parts = [
            self.workflow_mode,
            self.target_kind,
            self.workflow_phase,
            self.active_mode,
            self.user_prompt,
            self.current_prompt_or_topic,
            self.current_submission_or_draft,
            self.accepted_memory_summary,
            self.writing_goal,
            self.outline_summary,
            self.paper_or_proof_draft_summary,
            self.recent_activity_summary,
            self.target_statement,
            self.lean_template,
            self.formal_sketch,
            self.lean_error,
            self.rejection_feedback,
            self.proof_attempt_feedback,
            self.source_title,
            self.source_type,
            self.source_id,
            self.run_id,
            " ".join(self.source_titles),
            " ".join(self.dependency_names),
            " ".join(self.imports),
        ]
        return hashlib.sha256("\n\n".join(parts).encode("utf-8")).hexdigest()

    def search_text(self) -> str:
        return "\n\n".join(
            part
            for part in [
                self.user_prompt,
                self.current_prompt_or_topic,
                self.current_submission_or_draft,
                self.accepted_memory_summary,
                self.writing_goal,
                self.outline_summary,
                self.paper_or_proof_draft_summary,
                self.recent_activity_summary,
                self.target_statement,
                self.lean_template,
                self.formal_sketch,
                self.lean_error,
                self.rejection_feedback,
                self.proof_attempt_feedback,
                self.accepted_solver_summary,
                self.source_title,
                " ".join(self.source_titles),
            ]
            if part and part.strip()
        )


class AssistantProofSupport(BaseModel):
    """One proof support selected for the Assistant pack."""

    search_id: str
    corpus: ProofSearchCorpus
    corpus_scope: str = ""
    source_kind: str = "verified_proof"
    proof_id: str
    session_id: str = ""
    run_id: str = ""
    fingerprint: str = ""
    theorem_name: str = ""
    theorem_statement: str
    proof_description: str = ""
    imports: list[str] = Field(default_factory=list)
    dependency_names: list[str] = Field(default_factory=list)
    theorem_statement_hash: str = ""
    lean_code_hash: str = ""
    canonical_uri: str = ""
    source_type: str = ""
    source_id: str = ""
    source_title: str = ""
    novelty_tier: str = ""
    novelty_reasoning: str = ""
    novelty_scope: Literal["standalone", "group"] = "standalone"
    novelty_group_claim: str = ""
    novelty_group_proof_ids: list[str] = Field(default_factory=list)
    created_at: str = ""
    relevance_reason: str = ""
    transfer_hint: str = ""
    proof_kind: str = "individual"
    master_proof_root_name: str = ""
    master_proof_step_names: list[str] = Field(default_factory=list)
    has_hydrated_code: bool = False
    lean_code: str = ""
    retrieval_lanes: list[str] = Field(default_factory=list)
    occurrence_provenance: list[dict[str, str]] = Field(default_factory=list)
    occurrence_total: int = 0
    occurrence_omitted: int = 0

    @classmethod
    def from_record(
        cls,
        record: UnifiedProofSearchRecord,
        *,
        relevance_reason: str = "",
        transfer_hint: str = "",
    ) -> "AssistantProofSupport":
        occurrences = record.metadata.get("assistant_occurrences")
        if not isinstance(occurrences, list):
            occurrence = {
                "search_id": record.search_id,
                "proof_id": record.proof_id,
                "corpus": record.corpus,
                "corpus_scope": record.corpus_scope or record.release_id,
                "session_id": record.session_id,
                "run_id": record.run_id,
                "source_type": record.source_type,
                "source_id": record.source_id,
                "source_title": record.source_title,
                "live_context_status": record.live_context_status,
                "live_context_owner_run_id": record.live_context_owner_run_id,
                "live_context_pruned_at": record.live_context_pruned_at,
                "live_context_pruned_by": record.live_context_pruned_by,
            }
            if record.metadata.get("assistant_exclude_standalone_exact_duplicate_emphasis") is True:
                occurrence["assistant_exclude_standalone_exact_duplicate_emphasis"] = "true"
            occurrences = [occurrence]
        lanes = record.metadata.get("assistant_retrieval_lanes")
        if not isinstance(lanes, list):
            lanes = []
        return cls(
            search_id=record.search_id,
            corpus=record.corpus,
            corpus_scope=record.corpus_scope or record.release_id,
            source_kind=record.source_kind,
            proof_id=record.proof_id,
            session_id=record.session_id,
            run_id=record.run_id,
            fingerprint=record.external_fingerprint,
            theorem_name=record.theorem_name or record.display_title,
            theorem_statement=record.theorem_statement,
            proof_description=record.proof_description or record.formal_sketch,
            imports=list(record.imports or []),
            dependency_names=list(record.dependency_names or []),
            theorem_statement_hash=record.theorem_statement_hash,
            lean_code_hash=record.lean_code_hash,
            canonical_uri=record.canonical_uri,
            source_type=record.source_type,
            source_id=record.source_id,
            source_title=record.source_title,
            novelty_tier=record.novelty_tier,
            novelty_reasoning=record.novelty_reasoning,
            novelty_scope=record.novelty_scope,
            novelty_group_claim=record.novelty_group_claim,
            novelty_group_proof_ids=list(record.novelty_group_proof_ids),
            created_at=record.created_at,
            relevance_reason=relevance_reason,
            transfer_hint=transfer_hint,
            proof_kind=(
                MASTER_PROOF_KIND
                if record.metadata.get(SEARCH_METADATA_PROOF_KIND) == MASTER_PROOF_KIND
                else "individual"
            ),
            master_proof_root_name=str(record.metadata.get(SEARCH_METADATA_ROOT_NAME) or ""),
            master_proof_step_names=[
                str(name)
                for name in (record.metadata.get(SEARCH_METADATA_STEP_NAMES) or [])
                if str(name or "").strip()
            ],
            has_hydrated_code=bool((record.lean_code or "").strip()),
            lean_code=record.lean_code or "",
            retrieval_lanes=[str(value) for value in lanes if str(value)],
            occurrence_provenance=[
                {str(key): str(value) for key, value in occurrence.items()}
                for occurrence in occurrences
                if isinstance(occurrence, dict)
            ],
            occurrence_total=int(record.metadata.get("assistant_occurrence_total") or len(occurrences)),
            occurrence_omitted=int(record.metadata.get("assistant_occurrence_omitted") or 0),
        )

    @property
    def is_master_proof(self) -> bool:
        return self.proof_kind == MASTER_PROOF_KIND

    def outline(self) -> tuple[str, bool]:
        """Return (text, is_outline): the proof's outline, or its full code when short.

        A master proof's outline is its solved template.
        """
        return proof_outline_text(
            self.lean_code or "",
            theorem_name=self.master_proof_root_name if self.is_master_proof else self.theorem_name,
            proof_kind=self.proof_kind,
            summary=(
                master_proof_outline_summary(self.master_proof_root_name, self.master_proof_step_names)
                if self.is_master_proof
                else None
            ),
        )

    def metadata_only_dump(self) -> dict:
        payload = self.model_dump(mode="json")
        payload["lean_code"] = ""
        payload["has_hydrated_code"] = bool(self.has_hydrated_code)
        return payload

    def event_preview_dump(self, *, occurrence_limit: int = 8) -> dict:
        payload = self.metadata_only_dump()
        occurrences = payload.get("occurrence_provenance", [])
        payload["occurrence_provenance"] = occurrences[:occurrence_limit]
        payload["occurrence_total"] = max(self.occurrence_total, len(occurrences))
        payload["occurrence_omitted"] = max(0, self.occurrence_total - len(payload["occurrence_provenance"]))
        payload["occurrence_detail_available"] = self.occurrence_total > len(payload["occurrence_provenance"])
        return payload


class AssistantSupportLineageOccurrence(BaseModel):
    """Metadata-only provenance for one occurrence of an Assistant support."""

    search_id: str = ""
    corpus: str = ""
    corpus_scope: str = ""
    session_id: str = ""
    run_id: str = ""
    source_type: str = ""
    source_id: str = ""
    source_title: str = ""


class AssistantSupportLineageResponse(BaseModel):
    """Bounded page of provenance for one support in one Assistant target pack."""

    target_hash: str
    support_search_id: str
    occurrence_total: int
    offset: int
    limit: int
    next_offset: int | None = None
    occurrences: list[AssistantSupportLineageOccurrence] = Field(default_factory=list)

class AssistantProofPack(BaseModel):
    """Latest non-blocking proof-support pack for one target snapshot."""

    schema_version: str = ASSISTANT_PROOF_PACK_SCHEMA_VERSION
    created_at: str = Field(default_factory=_now_iso)
    workflow_mode: AssistantWorkflowMode
    target_kind: AssistantTargetKind
    target_hash: str
    query_summary: str = ""
    freshness: AssistantFreshness = "fresh"
    results: list[AssistantProofSupport] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    selection_mode: AssistantSelectionMode = "assistant_llm"
    assistant_role_id: str = ""
    assistant_model_id: str = ""
    candidate_count: int = 0
    shortlist_count: int = 0
    selection_reasoning: str = ""
    retrieval_observability: dict = Field(default_factory=dict)

    def to_prompt_context(
        self,
        *,
        listing_only: bool = False,
        retrieved_excerpts: str = "",
        metadata_only: bool = False,
    ) -> str:
        return self._to_prompt_context(
            heading="ASSISTANT RETRIEVED PROOF SUPPORT",
            listing_only=listing_only,
            retrieved_excerpts=retrieved_excerpts,
            metadata_only=metadata_only,
        )

    def to_memory_prompt_context(self, *, listing_only: bool = False, retrieved_excerpts: str = "") -> str:
        return self._to_prompt_context(
            heading="ASSISTANT RETRIEVED MEMORY SUPPORT",
            listing_only=listing_only,
            retrieved_excerpts=retrieved_excerpts,
        )

    def retrieval_source_text(self) -> str:
        """The supports' full Lean code, for moving this pack to retrieval."""
        sections = [
            f"Lean 4 code of {support.theorem_name or support.proof_id} "
            f"({support.theorem_statement.strip()}):\n{support.lean_code.strip()}"
            for support in self.results[:7]
            if (support.lean_code or "").strip()
        ]
        return "\n\n".join(sections)

    def _to_prompt_context(
        self,
        *,
        heading: str,
        listing_only: bool,
        retrieved_excerpts: str,
        metadata_only: bool = False,
    ) -> str:
        """Render the pack.

        Each support is shown as its outline (or its full code when short), or with
        its code left out when ``listing_only`` is set. Code is never cut off; a
        support whose code is hidden either way stays offered for expansion.
        ``metadata_only`` shows no code and offers nothing.
        """
        if not self.results:
            warning = " ".join(self.warnings).strip()
            support_label = "memory" if "MEMORY" in heading else "proof"
            return f"[Assistant {support_label} support unavailable. {warning}]".strip()

        lines = [
            heading,
            f"Target hash: {self.target_hash}",
            f"Freshness: {self.freshness}",
            f"Selection mode: {self.selection_mode}",
            f"Query summary: {self.query_summary or '[not provided]'}",
            (
                "These are Lean-verified theorem records. Use them only when their exact statement "
                "or proof structure materially helps the user's objective/current task. They may "
                "provide mathematical context, bounds, invariants, impossibility arguments, "
                "decomposition patterns, dependencies, or tactics. They do not override or "
                "mathematically reinterpret the user objective, prove informal applicability, or "
                "require the current work to become mathematical. Ignore unrelated records."
            ),
        ]
        notice_index = len(lines)
        offered = False
        for index, support in enumerate(self.results[:7], start=1):
            lean_code = "" if metadata_only else (support.lean_code or "").strip()
            handle = ""
            if not lean_code:
                code_lines = ["Lean code: [metadata-only support; use theorem/dependency shape only]"]
            else:
                text, is_outline = ("", True) if listing_only else support.outline()
                if is_outline:
                    # Hidden code is never cut off: the outline (or nothing, in a
                    # listing) is shown and the proof stays offered for expansion.
                    handle = register_proof(
                        proof_id=support.proof_id,
                        theorem_name=support.theorem_name,
                        theorem_statement=support.theorem_statement,
                        lean_code=lean_code,
                        proof_kind=support.proof_kind,
                    )
                    code_lines = (
                        ["Lean 4 code: hidden for the prompt budget."]
                        if listing_only
                        else [outline_start_line(handle), text]
                    )
                    code_lines.append(entry_end_marker(handle))
                    offered = True
                else:
                    code_lines = ["Lean 4 Code:", text]
            heading = f"{index}. {support.theorem_name or '[unnamed theorem]'}"
            if handle:
                kind_label = "MASTER PROOF, " if support.is_master_proof else ""
                heading += f" ({kind_label}id {handle})"
            lines.extend(
                [
                    "",
                    heading,
                    f"Source: {support.corpus} {support.corpus_scope}".strip(),
                    f"Source kind: {support.source_kind}",
                    f"Proof ID: {support.proof_id}",
                    f"Fingerprint: {support.fingerprint or '[none]'}",
                    f"Why relevant: {support.relevance_reason or '[ranked as relevant by Assistant retrieval]'}",
                    f"Transfer hint: {support.transfer_hint or '[inspect statement/dependencies for reusable proof shape]'}",
                    (
                        "Novelty scope: finite verified group only; do not attribute the stored "
                        "novelty tier or combined claim to this theorem alone."
                        if support.novelty_scope == "group"
                        else "Novelty scope: accepted Lean statement alone."
                    ),
                    *(
                        [
                            f"Group claim: {support.novelty_group_claim or '[not recorded]'}",
                            f"Required group proof IDs: {', '.join(support.novelty_group_proof_ids) or '[not recorded]'}",
                        ]
                        if support.novelty_scope == "group"
                        else []
                    ),
                    f"Statement: {support.theorem_statement}",
                    f"Description: {support.proof_description or '[none]'}",
                    f"Imports: {', '.join(support.imports) or '[none]'}",
                    f"Dependencies: {', '.join(support.dependency_names) or '[none]'}",
                    f"Theorem statement hash: {support.theorem_statement_hash or '[none]'}",
                    f"Lean code hash: {support.lean_code_hash or '[none]'}",
                    f"Canonical URI: {support.canonical_uri or '[none]'}",
                    *code_lines,
                ]
            )
        if retrieved_excerpts.strip():
            lines.extend(
                [
                    "",
                    "The Lean 4 code of these supports was moved to retrieval to fit the prompt. "
                    "Most relevant excerpts:",
                    retrieved_excerpts.strip(),
                ]
            )
        if offered:
            lines.insert(notice_index, PROOF_OUTLINE_NOTICE)
        if self.warnings:
            lines.extend(["", "Assistant warnings:", *[f"- {warning}" for warning in self.warnings]])
        return "\n".join(lines)

    def metadata_only_dump(self) -> dict:
        payload = self.model_dump(mode="json")
        payload["results"] = [result.metadata_only_dump() for result in self.results]
        return payload


class LatestAssistantProofPackResponse(BaseModel):
    """Metadata-only latest Assistant pack exposed to UI clients."""

    enabled: bool
    has_pack: bool
    results: list[dict] = Field(default_factory=list)
    disabled_reason: str = ""
    schema_version: str = ""
    created_at: str = ""
    workflow_mode: str = ""
    target_kind: str = ""
    target_hash: str = ""
    query_summary: str = ""
    freshness: str = ""
    warnings: list[str] = Field(default_factory=list)
    selection_mode: str = ""
    assistant_role_id: str = ""
    assistant_model_id: str = ""
    candidate_count: int = 0
    shortlist_count: int = 0
    selection_reasoning: str = ""
    retrieval_observability: dict = Field(default_factory=dict)

