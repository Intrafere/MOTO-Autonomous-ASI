"""Fail-closed proposer and Validator agents for proof live-context pruning."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Awaitable, Callable, Optional, TypeVar

from pydantic import ValidationError

from backend.autonomous.prompts.proof_pruning_prompts import (
    build_proof_pruning_proposer_prompt,
    build_proof_pruning_repair_prompt,
    build_proof_pruning_validator_prompt,
    proposer_contract_text,
    validator_contract_text,
)
from backend.shared.api_client_manager import api_client_manager
from backend.shared.config import rag_config
from backend.shared.json_parser import (
    parse_json,
    sanitize_model_output_for_retry_context,
)
from backend.shared.models import (
    ModelConfig,
    ProofPruneCommitIntent,
    ProofPruneGuardResult,
    ProofPruneProposal,
    ProofPruneReviewResult,
    ProofPruneSnapshot,
    ProofPruneValidation,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
)
from backend.shared.response_extraction import empty_reply_message, extract_message_text
from backend.shared.utils import count_tokens


class ProofPruningError(RuntimeError):
    """Base class for Build 03 pruning-only failures."""


class ProofPruningContractError(ProofPruningError):
    """Both the original and bounded repair response violated the contract."""


class ProofPruningContextError(ProofPruningError):
    """Mandatory snapshot material could not fit the configured role budget."""


class ProofPruningStaleSnapshotError(ProofPruningError):
    """The immutable snapshot no longer matches the canonical proof store."""


T = TypeVar("T")


def proof_run_role_suffix(scope: str, proof_run_id: str) -> str:
    """Return a stable, sanitized, collision-resistant role suffix."""
    normalized_scope = re.sub(r"[^a-z0-9]+", "_", str(scope or "").lower()).strip("_")
    normalized_run = re.sub(
        r"[^a-z0-9]+", "_", str(proof_run_id or "").lower()
    ).strip("_")
    digest = hashlib.sha256(str(proof_run_id or "").encode("utf-8")).hexdigest()[:10]
    readable = normalized_run[:32] or "run"
    return f"{normalized_scope or 'proof'}_{readable}_{digest}"


def model_config_from_proof_role(config: ProofRoleConfigSnapshot) -> ModelConfig:
    """Copy every routed role field without hidden defaults."""
    return ModelConfig(
        provider=config.provider,
        model_id=config.model_id,
        openrouter_model_id=(
            config.model_id if config.provider == "openrouter" else None
        ),
        openrouter_provider=config.openrouter_provider,
        openrouter_reasoning_effort=config.openrouter_reasoning_effort,
        lm_studio_fallback_id=config.lm_studio_fallback_id,
        context_window=config.context_window,
        max_output_tokens=config.max_output_tokens,
        supercharge_enabled=config.supercharge_enabled,
        supercharge_acceptance_depth=config.supercharge_acceptance_depth,
        temperature=config.temperature,
        max_call_seconds=config.max_call_seconds,
    )


def parse_proof_prune_proposal(content: str) -> ProofPruneProposal:
    data = parse_json(content)
    if not isinstance(data, dict):
        raise ValueError("Proof pruning proposer output must be one JSON object.")
    return ProofPruneProposal.model_validate(data)


def parse_proof_prune_validation(
    content: str,
    *,
    expected_proof_id: str,
    expected_supporting_proof_ids: Optional[list[str]] = None,
) -> ProofPruneValidation:
    data = parse_json(content)
    if not isinstance(data, dict):
        raise ValueError("Proof pruning Validator output must be one JSON object.")
    result = ProofPruneValidation.model_validate(data)
    if result.proof_id != expected_proof_id:
        raise ValueError("Validator proof_id did not match the proposed proof.")
    if result.supporting_proof_ids != list(expected_supporting_proof_ids or []):
        raise ValueError(
            "Validator supporting_proof_ids did not match the proposal."
        )
    if result.decision == "accept" and not result.coverage_confirmed:
        raise ValueError("Accepted pruning validation must confirm coverage.")
    return result


def validate_proposal_against_snapshot(
    proposal: ProofPruneProposal,
    snapshot: ProofPruneSnapshot,
) -> ProofPruneGuardResult:
    if proposal.action == "no_prune":
        return ProofPruneGuardResult(allowed=True)

    aggregate = {entry.proof_id: entry for entry in snapshot.whole_set}
    descriptors = {
        entry.proof_id: entry for entry in snapshot.candidate_descriptors
    }
    target = aggregate.get(str(proposal.proof_id or ""))
    reasons = []
    if target is None:
        reasons.append("target_not_in_snapshot")
    else:
        if not target.eligible_candidate:
            reasons.append("target_not_eligible")
        reasons.extend(target.protected_reasons)
        if proposal.expected_theorem_hash != target.canonical_theorem_hash:
            reasons.append("theorem_hash_mismatch")
        if proposal.expected_lean_hash != target.canonical_lean_hash:
            reasons.append("lean_hash_mismatch")
        if target.dependency_extraction_status != "complete":
            reasons.append("dependency_extraction_incomplete")
        if target.dependent_count:
            reasons.append("active_dependency_root")
        if proposal.proof_id not in descriptors:
            reasons.append("target_evidence_unavailable")
        for support_id in proposal.supporting_proof_ids:
            support = aggregate.get(support_id)
            descriptor = descriptors.get(support_id)
            if support is None:
                reasons.append(f"support_not_in_snapshot:{support_id}")
                continue
            if descriptor is None:
                reasons.append(f"support_evidence_unavailable:{support_id}")
            if support.dependency_extraction_status != "complete":
                reasons.append(f"support_dependency_incomplete:{support_id}")
            if support.protected_reasons and any(
                reason == "dependency_extraction_incomplete"
                for reason in support.protected_reasons
            ):
                reasons.append(f"support_protected:{support_id}")
            if descriptor and any(
                dependency.kind == "moto"
                and str(dependency.source_ref or dependency.name or "").strip()
                == proposal.proof_id
                for dependency in descriptor.dependencies
            ):
                reasons.append(f"support_depends_on_target:{support_id}")
    return ProofPruneGuardResult(
        allowed=not reasons,
        proof_id=proposal.proof_id,
        reasons=list(dict.fromkeys(reasons)),
    )


class _ProofPruningRole:
    def __init__(
        self,
        *,
        role_id: str,
        task_prefix: str,
        role_config: ProofRoleConfigSnapshot,
    ) -> None:
        self.role_id = role_id
        self.task_prefix = task_prefix
        self.role_config = role_config
        self.task_sequence = 0
        api_client_manager.configure_role(
            role_id,
            model_config_from_proof_role(role_config),
        )

    def _task_id(self) -> str:
        self.task_sequence += 1
        return f"{self.task_prefix}_{self.task_sequence:03d}"

    @staticmethod
    def _extract_content(response) -> str:
        if not response or not response.get("choices"):
            raise ValueError("Proof pruning role returned no model choices.")
        content = extract_message_text(response["choices"][0].get("message", {}))
        if not content:
            raise ValueError(empty_reply_message("Proof pruning role", response))
        return content

    async def _generate_parse_with_one_repair(
        self,
        *,
        prompt: str,
        contract: str,
        parser: Callable[[str], T],
    ) -> T:
        max_input_tokens = rag_config.get_available_input_tokens(
            self.role_config.context_window,
            self.role_config.max_output_tokens,
        )
        prompt_tokens = count_tokens(prompt)
        if prompt_tokens > max_input_tokens:
            raise ProofPruningContextError(
                "Mandatory proof-pruning context exceeds the configured input "
                f"budget ({prompt_tokens} > {max_input_tokens})."
            )

        task_id = self._task_id()
        response = await api_client_manager.generate_completion(
            task_id=task_id,
            role_id=self.role_id,
            model=self.role_config.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.role_config.max_output_tokens,
        )
        content = ""
        try:
            # An empty reply gets the same one bounded repair as a broken contract.
            content = self._extract_content(response)
            return parser(content)
        except (ValueError, TypeError, ValidationError) as first_error:
            visible_output = sanitize_model_output_for_retry_context(
                content,
                max_chars=2000,
            )
            repair_prompt = build_proof_pruning_repair_prompt(
                contract=contract,
                error_summary=str(first_error),
            )
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": visible_output},
                {"role": "user", "content": repair_prompt},
            ]
            retry_tokens = sum(count_tokens(message["content"]) for message in messages)
            if retry_tokens > max_input_tokens:
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "user", "content": repair_prompt},
                ]
                retry_tokens = sum(
                    count_tokens(message["content"]) for message in messages
                )
            if retry_tokens > max_input_tokens:
                raise ProofPruningContextError(
                    "The bounded proof-pruning repair prompt does not fit the "
                    "configured input budget."
                ) from first_error
            retry_response = await api_client_manager.generate_completion(
                task_id=f"{task_id}_retry",
                role_id=self.role_id,
                model=self.role_config.model_id,
                messages=messages,
                max_tokens=self.role_config.max_output_tokens,
            )
            retry_content = self._extract_content(retry_response)
            try:
                return parser(retry_content)
            except (ValueError, TypeError, ValidationError) as retry_error:
                raise ProofPruningContractError(
                    "Proof-pruning output remained contract-invalid after one "
                    "bounded repair."
                ) from retry_error


class ProofPruningProposerAgent(_ProofPruningRole):
    def _prompt_without_lean(self, snapshot: ProofPruneSnapshot) -> str:
        return build_proof_pruning_proposer_prompt(snapshot, include_lean=False)

    def _section_snapshots(
        self,
        snapshot: ProofPruneSnapshot,
    ) -> list[ProofPruneSnapshot]:
        """Build candidate-centered bounded review sections.

        Every eligible target gets its own section with the strongest available
        semantic contrasts/supports. The compact whole-set ledger remains in
        every section, so no target is selected merely because it appeared on an
        earlier chronological page.
        """
        max_input = rag_config.get_available_input_tokens(
            self.role_config.context_window,
            self.role_config.max_output_tokens,
        )
        descriptors = {
            item.proof_id: item for item in snapshot.candidate_descriptors
        }
        aggregate = {item.proof_id: item for item in snapshot.whole_set}
        eligible_ids = [
            item.proof_id
            for item in sorted(
                snapshot.whole_set,
                key=lambda item: (item.created_at, item.proof_id),
            )
            if item.eligible_candidate and item.proof_id in descriptors
        ]
        pages: list[ProofPruneSnapshot] = []
        for target_id in eligible_ids:
            target = descriptors[target_id]
            target_entry = aggregate[target_id]
            ranked_supports = sorted(
                (
                    descriptor
                    for descriptor in snapshot.candidate_descriptors
                    if descriptor.proof_id != target_id
                    and not (
                        "dependency_extraction_incomplete"
                        in descriptor.protected_reasons
                    )
                ),
                key=lambda descriptor: (
                    -int(
                        target.canonical_theorem_hash
                        == descriptor.canonical_theorem_hash
                        and target.canonical_lean_hash
                        == descriptor.canonical_lean_hash
                    ),
                    -int(
                        target.source_type == descriptor.source_type
                        and target.source_id == descriptor.source_id
                    ),
                    -int(
                        descriptor.proof_id
                        in {
                            dependency.source_ref or dependency.name
                            for dependency in target.dependencies
                            if dependency.kind == "moto"
                        }
                    ),
                    -aggregate.get(
                        descriptor.proof_id,
                        target_entry,
                    ).estimated_context_tokens,
                    descriptor.created_at,
                    descriptor.proof_id,
                ),
            )
            section_descriptors = [target]
            single = snapshot.model_copy(
                update={
                    "candidate_descriptors": section_descriptors,
                    "evidence_bounded": True,
                }
            )
            if count_tokens(self._prompt_without_lean(single)) > max_input:
                raise ProofPruningContextError(
                    "One candidate-centered semantic proof-pruning section exceeds the "
                    "configured input budget even with Lean code omitted."
                )
            for support in ranked_supports:
                candidate_descriptors = [*section_descriptors, support]
                candidate = snapshot.model_copy(
                    update={
                        "candidate_descriptors": candidate_descriptors,
                        "evidence_bounded": True,
                    }
                )
                if count_tokens(self._prompt_without_lean(candidate)) <= max_input:
                    section_descriptors = candidate_descriptors
                if len(section_descriptors) >= 9:
                    break
            pages.append(snapshot.model_copy(
                update={
                    "candidate_descriptors": section_descriptors,
                    "evidence_bounded": True,
                }
            ))
        return pages

    async def propose(self, snapshot: ProofPruneSnapshot) -> ProofPruneProposal:
        prompt = build_proof_pruning_proposer_prompt(snapshot, include_lean=True)
        max_input = rag_config.get_available_input_tokens(
            self.role_config.context_window,
            self.role_config.max_output_tokens,
        )
        if count_tokens(prompt) > max_input:
            prompt = build_proof_pruning_proposer_prompt(
                snapshot,
                include_lean=False,
            )
        if count_tokens(prompt) > max_input:
            proposals: list[ProofPruneProposal] = []
            for section in self._section_snapshots(snapshot):
                section_prompt = self._prompt_without_lean(section)
                result = await self._generate_parse_with_one_repair(
                    prompt=section_prompt,
                    contract=proposer_contract_text(),
                    parser=parse_proof_prune_proposal,
                )
                if result.action == "propose_prune":
                    proposals.append(result)
            if not proposals:
                return ProofPruneProposal(
                    action="no_prune",
                    proof_id=None,
                    expected_theorem_hash=None,
                    expected_lean_hash=None,
                    prune_category=None,
                    supporting_proof_ids=[],
                    coverage_claims=[],
                    reasoning=(
                        "All bounded semantic evidence sections declined pruning."
                    ),
                )
            if len(proposals) == 1:
                return proposals[0]
            return await self._arbitrate_section_proposals(snapshot, proposals)
        return await self._generate_parse_with_one_repair(
            prompt=prompt,
            contract=proposer_contract_text(),
            parser=parse_proof_prune_proposal,
        )

    async def _arbitrate_section_proposals(
        self,
        snapshot: ProofPruneSnapshot,
        proposals: list[ProofPruneProposal],
    ) -> ProofPruneProposal:
        required_ids = {str(proposal.proof_id) for proposal in proposals}
        for proposal in proposals:
            required_ids.update(proposal.supporting_proof_ids)
        arbitration_snapshot = snapshot.model_copy(
            update={
                "candidate_descriptors": [
                    descriptor
                    for descriptor in snapshot.candidate_descriptors
                    if descriptor.proof_id in required_ids
                ],
                "evidence_bounded": True,
            }
        )
        evidence_prompt = build_proof_pruning_proposer_prompt(
            arbitration_snapshot,
            include_lean=False,
        )
        prompt = (
            "Several bounded semantic proof-pruning sections independently "
            "nominated targets. Conservatively choose at most one proposal whose "
            "cited retained supports preserve every material contribution across "
            "the whole-set ledger. Do not invent or alter proof IDs, hashes, "
            "categories, supports, or coverage claims. If the proposals conflict "
            "or the bounded evidence is insufficient, return no_prune.\n\n"
            f"WHOLE-SET AND CITED EVIDENCE:\n"
            f"{evidence_prompt}\n\n"
            "SECTION PROPOSALS:\n"
            f"{json.dumps([item.model_dump(mode='json') for item in proposals], ensure_ascii=False, sort_keys=True)}"
        )
        max_input = rag_config.get_available_input_tokens(
            self.role_config.context_window,
            self.role_config.max_output_tokens,
        )
        if count_tokens(prompt) > max_input:
            raise ProofPruningContextError(
                "Global proof-pruning arbitration exceeds the configured input "
                "budget; no section proposal can be safely selected."
            )

        def parse_arbitration(content: str) -> ProofPruneProposal:
            result = parse_proof_prune_proposal(content)
            if result.action == "no_prune":
                return result
            matching = [
                proposal
                for proposal in proposals
                if result.model_dump(mode="json")
                == proposal.model_dump(mode="json")
            ]
            if not matching:
                raise ValueError(
                    "Section arbitration must return one proposal unchanged or no_prune."
                )
            return result

        return await self._generate_parse_with_one_repair(
            prompt=prompt,
            contract=proposer_contract_text(),
            parser=parse_arbitration,
        )


class ProofPruningValidatorAgent(_ProofPruningRole):
    async def validate(
        self,
        snapshot: ProofPruneSnapshot,
        proposal: ProofPruneProposal,
        guard: ProofPruneGuardResult,
    ) -> ProofPruneValidation:
        guard_summary = json.dumps(
            guard.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
        )
        prompt = build_proof_pruning_validator_prompt(
            snapshot,
            proposal,
            guard_summary=guard_summary,
            include_lean=True,
        )
        max_input = rag_config.get_available_input_tokens(
            self.role_config.context_window,
            self.role_config.max_output_tokens,
        )
        if count_tokens(prompt) > max_input:
            prompt = build_proof_pruning_validator_prompt(
                snapshot,
                proposal,
                guard_summary=guard_summary,
                include_lean=False,
            )
        if count_tokens(prompt) > max_input:
            required_ids = {
                str(proposal.proof_id),
                *proposal.supporting_proof_ids,
            }
            validation_snapshot = snapshot.model_copy(
                update={
                    "candidate_descriptors": [
                        descriptor
                        for descriptor in snapshot.candidate_descriptors
                        if descriptor.proof_id in required_ids
                    ],
                    "evidence_bounded": True,
                }
            )
            prompt = build_proof_pruning_validator_prompt(
                validation_snapshot,
                proposal,
                guard_summary=guard_summary,
                include_lean=False,
            )
        return await self._generate_parse_with_one_repair(
            prompt=prompt,
            contract=validator_contract_text(),
            parser=lambda content: parse_proof_prune_validation(
                content,
                expected_proof_id=str(proposal.proof_id),
                expected_supporting_proof_ids=proposal.supporting_proof_ids,
            ),
        )


class ProofPruningReviewService:
    """Run one side-effect-free proposer -> guard -> Validator review."""

    def __init__(
        self,
        *,
        runtime_snapshot: ProofRuntimeConfigSnapshot,
        scope: str,
        proof_run_id: str,
    ) -> None:
        suffix = proof_run_role_suffix(scope, proof_run_id)
        self.proposer = ProofPruningProposerAgent(
            role_id=f"autonomous_proof_prune_proposer_{suffix}",
            task_prefix="proof_prune_propose",
            role_config=runtime_snapshot.paper,
        )
        self.validator = ProofPruningValidatorAgent(
            role_id=f"autonomous_proof_prune_validator_{suffix}",
            task_prefix="proof_prune_validate",
            role_config=runtime_snapshot.validator,
        )

    async def review(
        self,
        snapshot: ProofPruneSnapshot,
        *,
        current_revision: Optional[int] = None,
        event_callback: Optional[
            Callable[[str, dict], Awaitable[None]]
        ] = None,
    ) -> ProofPruneReviewResult:
        proposal = await self.proposer.propose(snapshot)
        if proposal.action == "no_prune":
            return ProofPruneReviewResult(
                outcome="no_prune",
                proposal=proposal,
            )

        guard = validate_proposal_against_snapshot(proposal, snapshot)
        if event_callback is not None:
            await event_callback("proposed", proposal.model_dump(mode="json"))
        if not guard.allowed:
            return ProofPruneReviewResult(
                outcome="rejected",
                proposal=proposal,
                validation=ProofPruneValidation(
                    decision="reject",
                    proof_id=str(proposal.proof_id),
                    supporting_proof_ids=list(proposal.supporting_proof_ids),
                    coverage_confirmed=False,
                    reasoning=(
                        "Deterministic proof identity, dependency, or protection "
                        "guards rejected the proposal before semantic validation: "
                        + ", ".join(guard.reasons)
                    )[:4000],
                ),
            )
        validation = await self.validator.validate(snapshot, proposal, guard)
        if validation.decision == "reject":
            return ProofPruneReviewResult(
                outcome="rejected",
                proposal=proposal,
                validation=validation,
            )
        if (
            current_revision is not None
            and current_revision != snapshot.proof_set_revision
        ):
            raise ProofPruningStaleSnapshotError(
                "The proof set changed while pruning validation was in flight."
            )
        return ProofPruneReviewResult(
            outcome="commit_intent",
            proposal=proposal,
            validation=validation,
            commit_intent=ProofPruneCommitIntent(
                snapshot_id=snapshot.snapshot_id,
                proof_id=str(proposal.proof_id),
                owning_run_id=snapshot.owning_run_id,
                proof_set_revision=snapshot.proof_set_revision,
                expected_theorem_hash=str(proposal.expected_theorem_hash),
                expected_lean_hash=str(proposal.expected_lean_hash),
                prune_category=str(proposal.prune_category),
                supporting_proof_ids=list(proposal.supporting_proof_ids),
                supporting_proof_fingerprints={
                    descriptor.proof_id: descriptor.descriptor_fingerprint
                    for descriptor in snapshot.candidate_descriptors
                    if descriptor.proof_id in proposal.supporting_proof_ids
                },
                target_dependency_fingerprint=next(
                    descriptor.dependency_fingerprint
                    for descriptor in snapshot.candidate_descriptors
                    if descriptor.proof_id == proposal.proof_id
                ),
                target_descriptor_fingerprint=next(
                    descriptor.descriptor_fingerprint
                    for descriptor in snapshot.candidate_descriptors
                    if descriptor.proof_id == proposal.proof_id
                ),
                evidence_policy_version=snapshot.evidence_policy_version,
                evidence_fingerprint=snapshot.evidence_fingerprint,
                trigger_reasons=snapshot.trigger_reasons,
                proposer_reasoning=proposal.reasoning,
                validator_reasoning=validation.reasoning,
            ),
        )
