from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .law_evidence import record_checker_assertion
from .model import FakeAssistantMemory, FakeLean, FakeProvider, FakeSmt, WorkflowEvent, WorkflowMode, WorkflowPhase
from .provider_error_activity_inventory import PROVIDER_ERROR_ACTIVITY_EVENTS


AdapterType = Literal[
    "model",
    "focused_production",
    "real_route",
    "real_coordinator",
    "browser_smoke",
]


class InvariantState(Protocol):
    runtime_root: Path
    mode: WorkflowMode
    phase: WorkflowPhase
    allow_mathematical_proofs: bool
    allow_research_papers: bool
    provider: FakeProvider
    lean: FakeLean
    smt: FakeSmt
    assistant: FakeAssistantMemory
    autonomous_proofs: set[str]
    manual_proofs_active: set[str]
    manual_proofs_archived: set[str]
    manual_proofs_before_clear: set[str]
    active_owners: set[WorkflowMode]
    background_owners: set[WorkflowMode]
    pending_child_tasks: int
    stale_child_outputs_fenced: bool
    stale_child_outputs_accepted: int
    truncation_failures: int
    provider_pause_from_truncation: int
    hosted_desktop_route_attempted: bool
    hosted_desktop_route_unavailable: bool
    hosted_route_attempts: set[str]
    hosted_route_unavailable: set[str]
    active_state_cleared: bool
    history_preserved: bool
    completed_brainstorm_generated_paper: bool
    replayed_completed_brainstorm_handoff: bool
    pruned_papers: set[str]
    model_context_papers: set[str]
    runtime_root_violations: int
    resolved_runtime_paths: list[Path]
    prompt_user_direct_injected: bool
    validator_prompt_has_assistant_memory: bool
    proof_source_context_required: bool
    proof_source_context_present: bool
    generated_appendices_stripped: bool
    direct_sources_excluded_from_rag: bool
    mandatory_source_overflow_visible: bool
    exercise_observations: set[str]
    persisted_events: list[WorkflowEvent]
    terminal_stop_events: int
    proof_artifacts: set[str]
    visible_proofs: set[str]
    exportable_proofs: set[str]
    graph_proofs: set[str]
    future_memory_proofs: set[str]
    syntheticlib_eligible_proofs: set[str]
    owning_run_context_proofs: set[str]
    future_run_context_proofs: set[str]
    pruned_proof_occurrences: set[str]
    canonical_occurrences: dict[str, set[str]]
    automatic_prune_proposals: int
    validator_prune_acceptances: int
    automatic_prune_mutations: int
    no_prune_responses: int
    no_prune_errors: int
    pruning_review_pending: bool
    proof_progress_while_pruning_pending: int
    stale_prune_commit_attempts: int
    stale_prune_mutations: int
    pruning_success_from_context_overflow: int
    continuous_loop_active: bool
    continuous_loop_hidden_cap: int | None
    continuous_no_discovery_limit: int | None
    continuous_no_discovery_resets_on_candidate: bool
    continuous_no_discovery_activity_visible: bool
    continuous_source_reservations: int
    continuous_stop_available: bool
    continuous_restart_resumable: bool
    continuous_stops_on_no_candidates: bool
    continuous_round_activity_detailed: bool
    continuous_cleanup_leaks: int
    automatic_round_callers: int
    automatic_round_maximum: int
    automatic_round_stops_on_first_zero: bool
    candidate_list_contract_exercised: bool
    candidate_list_gate_before_proof_cost: bool
    candidate_list_any_novel_accepts: bool
    candidate_list_semantic_history_count: int
    candidate_list_scope_isolated: bool
    candidate_list_activity_complete: bool
    provider_retry_waits: int
    provider_retry_attempts: list[int]
    provider_retry_event_ids: set[str]
    provider_retry_correlation_ids: set[str]
    provider_retry_secret_leaks: int
    provider_retry_visible_after_reload: bool
    retry_wait_inventory_complete: bool
    retry_wait_inventory_assured: bool
    provider_error_inventory_complete: bool
    provider_error_inventory_route_attributed: bool
    cli_start_attempts: int
    cli_committed_starts: int
    cli_templates_saved: int
    cli_templates_after_rejected_start: int
    cli_template_credential_leaks: int
    cli_template_replays: int
    cli_template_replays_rejected: int
    cli_hosted_attempts: int
    cli_hosted_artifacts_written: int
    cli_control_file_written_before_ready: int
    cli_control_file_foreign_removals: int
    law_observations: set[str]
    law_violations: set[str]
    adverse_order_attempts: int
    fenced_adverse_order_attempts: int
    mutation_attempts: int
    atomic_mutations: int
    checkpoint: dict[str, object]
    events: list[WorkflowEvent]
    replay: list[str]


InvariantChecker = Callable[[InvariantState], None]


PAPER_PHASES = {
    WorkflowPhase.PAPER_TITLE,
    WorkflowPhase.PAPER_WRITING,
    WorkflowPhase.PAPER_PROOF,
}


@dataclass(frozen=True)
class InvariantSpec:
    invariant_id: str
    field: str
    crossed_fields: tuple[str, ...]
    adapters: tuple[AdapterType, ...]
    checker: InvariantChecker
    description: str


def _fail(model: InvariantState, message: str) -> None:
    replay = "\n".join(f"{index + 1}. {action}" for index, action in enumerate(model.replay))
    raise AssertionError(f"{message}\n\nReplay:\n{replay}")


def _assert_single_active_workflow(model: InvariantState) -> None:
    owners = model.active_owners | model.background_owners
    if model.mode is not WorkflowMode.NONE:
        owners.add(model.mode)
    if len(owners) > 1:
        _fail(model, f"Competing workflow owners are active: {sorted(owner.value for owner in owners)!r}")
    if model.mode is WorkflowMode.NONE and model.active_owners:
        _fail(model, "Public mode is idle while a top-level owner remains active.")
    if model.mode is not WorkflowMode.NONE and model.active_owners and model.active_owners != {model.mode}:
        _fail(model, "Public mode and active workflow ownership disagree.")


def _assert_child_tasks_count_as_active(model: InvariantState) -> None:
    if model.pending_child_tasks and not (model.active_owners | model.background_owners):
        _fail(model, "Pending child workflow activity exists while no owner workflow is active.")


def _assert_parent_action_fences_child_outputs(model: InvariantState) -> None:
    if not model.stale_child_outputs_fenced or model.stale_child_outputs_accepted:
        _fail(model, "A parent workflow action did not fence stale child outputs.")


def _assert_lean_disabled_means_no_invocations(model: InvariantState) -> None:
    if model.lean.blocked_invocations:
        _fail(model, "Lean was invoked while lean4_enabled was false.")


def _assert_smt_disabled_means_no_invocations(model: InvariantState) -> None:
    if model.smt.blocked_invocations:
        _fail(model, "SMT was invoked while smt_enabled was false.")


def _assert_hosted_proof_settings_unavailable(model: InvariantState) -> None:
    if model.hosted_desktop_route_attempted and not model.hosted_desktop_route_unavailable:
        _fail(model, "Hosted mode attempted to run a desktop-only proof settings route.")


def _assert_provider_retry_waits_visible(model: InvariantState) -> None:
    if model.provider_retry_waits and model.provider_retry_waits != len(model.provider_retry_attempts):
        _fail(model, "A provider retry wait did not produce its own Live Activity record.")


def _assert_all_retry_wait_sources_accounted(model: InvariantState) -> None:
    _assert_provider_retry_waits_visible(model)
    if not model.retry_wait_inventory_complete:
        _fail(model, "The production-wide retry-wait inventory is incomplete.")
    if not model.retry_wait_inventory_assured:
        _fail(model, "At least one classified retry wait does not use the assured Live Activity path.")


def _assert_provider_retry_identity_stable(model: InvariantState) -> None:
    if model.provider_retry_waits:
        if len(model.provider_retry_event_ids) != model.provider_retry_waits:
            _fail(model, "Provider retry attempts do not have distinct event identities.")
        if len(model.provider_retry_correlation_ids) != 1:
            _fail(model, "Provider retry attempts lost their stable correlation identity.")


def _assert_provider_retry_activity_secret_safe(model: InvariantState) -> None:
    if model.provider_retry_secret_leaks:
        _fail(model, "Provider retry Live Activity exposed secret-bearing error detail.")


def _assert_provider_retry_activity_persists(model: InvariantState) -> None:
    if model.provider_retry_waits and not model.provider_retry_visible_after_reload:
        _fail(model, "Provider retry Live Activity disappeared after reload.")


ROUTE_IDENTITY_WORKFLOW_MODES = frozenset({
    "autonomous", "aggregator", "compiler", "leanoj", "manual_proof_check", "translation",
})
_PLACEHOLDER_ROUTE_PROVIDERS = frozenset({"", "unknown", "configured_role", "provider"})
_OPENROUTER_FAMILY_PROVIDERS = frozenset({"openrouter"})
_OPENROUTER_HOST_ROUTING = frozenset({"pinned", "auto", "auto_fallback"})
# Provider- or account-wide events name the model only when the failing route carries one.
_ROUTE_LEVEL_PROVIDER_EVENTS = frozenset({"account_credits_exhausted", "free_models_exhausted"})


def provider_error_activity_events(events: list[WorkflowEvent]) -> list[WorkflowEvent]:
    """Return provider/API-error activity; overflow and lifecycle-only stops have their own laws."""
    return [
        event
        for event in events
        if event.event_type in PROVIDER_ERROR_ACTIVITY_EVENTS
        and (
            event.event_type != "auto_research_stopped"
            or (
                event.payload.get("notification_kind") == "model_error"
                and event.payload.get("reason") != "context_overflow"
            )
        )
    ]


def provider_error_route_identity_problem(event: WorkflowEvent) -> str | None:
    """Return why one provider-error activity item lacks full route identity, if it does."""
    payload = event.payload
    if str(payload.get("workflow_mode") or "") not in ROUTE_IDENTITY_WORKFLOW_MODES:
        return "names no valid workflow mode"
    if not payload.get("role_id"):
        return "names no role"
    provider = str(payload.get("provider") or "").strip().lower()
    if provider in _PLACEHOLDER_ROUTE_PROVIDERS:
        return "names a placeholder provider"
    if event.event_type not in _ROUTE_LEVEL_PROVIDER_EVENTS and not payload.get("model"):
        return "names no model"
    host_routing = payload.get("host_routing")
    if provider in _OPENROUTER_FAMILY_PROVIDERS:
        if host_routing not in _OPENROUTER_HOST_ROUTING:
            return "names no OpenRouter host routing"
        if host_routing in {"pinned", "auto_fallback"} and not payload.get("configured_host_provider"):
            return "names no configured host for a pinned route"
    elif host_routing != "direct":
        return "does not mark its non-OpenRouter route direct"
    identity = str(payload.get("route_identity") or "")
    if not identity or identity not in str(payload.get("message") or ""):
        return "does not render its route identity in the message"
    return None


def _assert_provider_error_route_identity(model: InvariantState) -> None:
    for event in provider_error_activity_events(model.events):
        problem = provider_error_route_identity_problem(event)
        if problem:
            _fail(model, f"Provider-error activity {event.event_type!r} {problem}.")


def _assert_provider_error_sources_route_attributed(model: InvariantState) -> None:
    if not model.provider_error_inventory_complete:
        _fail(model, "The production provider-error activity inventory is incomplete.")
    if not model.provider_error_inventory_route_attributed:
        _fail(model, "A provider-error activity source is neither route-attributed nor explicitly exempt.")


def _assert_truncation_is_attempt_failure(model: InvariantState) -> None:
    if model.truncation_failures and model.provider_pause_from_truncation:
        _fail(model, "Provider max-output truncation was treated as a provider pause.")


def _assert_at_least_one_output_enabled(model: InvariantState) -> None:
    rejected = any(
        event.event_type == "start_rejected" and event.payload.get("reason") == "no_allowed_outputs"
        for event in model.events
    )
    if not model.allow_mathematical_proofs and not model.allow_research_papers and not rejected:
        _fail(model, "A workflow state disabled both proofs and papers without rejecting start.")


def _assert_proofs_only_never_enters_paper_phase(model: WorkflowModel) -> None:
    if (
        model.mode is WorkflowMode.AUTONOMOUS
        and model.allow_mathematical_proofs
        and not model.allow_research_papers
        and model.phase in PAPER_PHASES
    ):
        _fail(model, f"Proofs-only autonomous run entered paper phase {model.phase.value!r}.")


def _assert_papers_only_skips_proof_work(model: WorkflowModel) -> None:
    if model.mode is WorkflowMode.AUTONOMOUS and not model.allow_mathematical_proofs:
        if model.lean.invocations or model.smt.invocations:
            _fail(model, "Papers-only autonomous run performed proof work.")


def _assert_provider_pause_preserves_checkpoint(model: InvariantState) -> None:
    if model.phase is WorkflowPhase.PAUSED:
        required = {
            "paused",
            "phase",
            "resume_phase",
            "source_type",
            "source_id",
            "trigger",
            "candidate_cursor",
            "proof_round",
        }
        missing = required - set(model.checkpoint)
        if missing:
            _fail(model, f"Provider pause checkpoint is missing {sorted(missing)!r}.")
        if model.checkpoint.get("paused") is not True:
            _fail(model, "Provider pause did not mark the checkpoint as paused.")


def _assert_stop_resume_preserves_pause(model: WorkflowModel) -> None:
    if model.checkpoint.get("paused") and model.checkpoint.get("stopped"):
        if not model.checkpoint.get("resume_phase"):
            _fail(model, "Stop during provider pause did not preserve the resume phase.")


def _assert_reset_wakes_without_corrupting_checkpoint(model: WorkflowModel) -> None:
    if model.provider.pause_count and model.checkpoint.get("paused") is False:
        if not model.checkpoint.get("phase"):
            _fail(model, "Provider reset cleared the checkpoint phase.")


def _assert_assistant_not_injected_into_validators(model: WorkflowModel) -> None:
    if model.assistant.validator_injections:
        _fail(model, "Assistant memory was injected into a validator role.")


def _assert_disabled_assistant_has_no_live_pack(model: WorkflowModel) -> None:
    if not model.assistant.enabled and model.assistant.live_pack:
        _fail(model, "Session History Memory is disabled but an Assistant pack remains live.")


def _assert_assistant_retrieval_non_blocking(model: WorkflowModel) -> None:
    if model.assistant.blocked_parent_count:
        _fail(model, "Assistant retrieval blocked parent workflow progress.")


def _assert_stagnant_pack_backoff_not_shutdown(model: WorkflowModel) -> None:
    if model.assistant.stagnant_backoff_count and model.assistant.shutdown_count:
        _fail(model, "Stagnant Assistant pack backoff shut down proof-memory retrieval.")


def _assert_manual_and_autonomous_proofs_are_isolated(model: WorkflowModel) -> None:
    overlap = model.autonomous_proofs.intersection(model.manual_proofs_active)
    if overlap:
        _fail(model, f"Manual active proofs overlap autonomous proofs: {sorted(overlap)!r}")


def _assert_autonomous_events_not_manual(model: WorkflowModel) -> None:
    leaked = [
        event
        for event in model.events
        if event.payload.get("scope") == "manual" and str(event.payload.get("proof_id", "")).startswith("auto")
    ]
    if leaked:
        _fail(model, "Autonomous proof events leaked into manual proof scope.")


def _assert_clear_archives_manual_proofs(model: InvariantState) -> None:
    if model.phase is WorkflowPhase.IDLE and model.mode is WorkflowMode.NONE and model.manual_proofs_active:
        _fail(model, "Clear/idle state still has active manual proofs.")
    missing = model.manual_proofs_before_clear - model.manual_proofs_archived
    if missing:
        _fail(model, f"Manual clear failed to archive active proofs: {sorted(missing)!r}")


def _assert_generated_appendices_stripped_from_prompts(model: WorkflowModel) -> None:
    if not model.generated_appendices_stripped:
        _fail(model, "Generated proof appendices were not stripped from model-visible prompts.")


def _assert_clear_removes_active_preserves_history(model: WorkflowModel) -> None:
    if model.active_state_cleared and not model.history_preserved:
        _fail(model, "Clear/reset removed preserved history.")


def _assert_completed_brainstorm_no_replay_handoff(model: WorkflowModel) -> None:
    if model.completed_brainstorm_generated_paper and model.replayed_completed_brainstorm_handoff:
        _fail(model, "Completed brainstorm with generated paper replayed proof/paper handoff.")


def _assert_pruned_papers_excluded_from_context(model: WorkflowModel) -> None:
    overlap = model.pruned_papers.intersection(model.model_context_papers)
    if overlap:
        _fail(model, f"Pruned papers remain in model context: {sorted(overlap)!r}")


def _assert_runtime_roots_are_active_roots(model: InvariantState) -> None:
    if model.runtime_root_violations:
        _fail(model, "Runtime state resolved outside the active runtime root.")
    for path in model.resolved_runtime_paths:
        try:
            path.resolve().relative_to(model.runtime_root.resolve())
        except ValueError:
            _fail(model, f"Runtime path resolved outside active root: {path!s}")


def _assert_frontend_events_include_scope_phase(model: WorkflowModel) -> None:
    checked_prefixes = ("proof_", "provider_", "assistant_", "workflow_")
    for event in model.events:
        if event.event_type.startswith(checked_prefixes):
            if "scope" not in event.payload or "phase" not in event.payload:
                _fail(model, f"Frontend event {event.event_type!r} lacks scope or phase.")


def _assert_context_overflow_route_identity(model: WorkflowModel) -> None:
    required = {"workflow_mode", "role_id", "configured_model", "configured_provider"}
    for event in model.events:
        if event.event_type not in {"context_overflow_error", "proof_context_overflow"}:
            continue
        missing = required - set(event.payload)
        if missing:
            _fail(model, f"{event.event_type!r} lacks route identity fields {sorted(missing)!r}.")
        has_effective_model = bool(event.payload.get("effective_model"))
        has_effective_provider = bool(event.payload.get("effective_provider"))
        if has_effective_model != has_effective_provider:
            _fail(model, f"{event.event_type!r} has incomplete effective route identity.")


def _assert_context_overflow_persists_across_reload(model: WorkflowModel) -> None:
    live = [
        event for event in model.events
        if event.event_type == "context_overflow_error"
        and event.payload.get("workflow_mode") == "autonomous"
        and event.payload.get("scope") != "continuous_manual"
    ]
    persisted = [
        event for event in model.persisted_events if event.event_type == "context_overflow_error"
    ]
    if live and not persisted:
        _fail(model, "Fatal context overflow activity was not persisted for reload.")
    if live and persisted and live[-1].payload != persisted[-1].payload:
        _fail(model, "Reloaded context overflow activity lost live event metadata.")


def _assert_context_overflow_terminal_stop_once(model: WorkflowModel) -> None:
    fatal_overflows = [
        event
        for event in model.events
        if event.event_type == "context_overflow_error" and event.payload.get("fatal") is not False
    ]
    if fatal_overflows and model.terminal_stop_events != 1:
        _fail(model, "Fatal context overflow did not produce exactly one terminal stop activity.")


def _assert_proof_context_overflow_nonfatal(model: InvariantState) -> None:
    proof_overflows = [
        event for event in model.events if event.event_type == "proof_context_overflow"
    ]
    candidate_local = [
        event for event in proof_overflows if event.payload.get("scope") == "candidate"
    ]
    if not proof_overflows:
        return
    if not candidate_local:
        _fail(model, "Proof overflow was emitted without candidate-local scope.")
    if any(
        event.payload.get("fatal") is not False or not event.payload.get("candidate_id")
        for event in candidate_local
    ):
        _fail(model, "Candidate-local proof overflow lost nonfatal candidate scope.")


def _assert_autonomous_mandatory_overflow_preserves_checkpoint(model: InvariantState) -> None:
    events = [
        event for event in model.events
        if event.event_type == "context_overflow_error"
        and event.payload.get("workflow_mode") == "autonomous"
        and event.payload.get("scope") == "checkpoint"
    ]
    if not events:
        return
    if any(
        event.payload.get("fatal") is not True
        or event.payload.get("checkpoint_preserved") is not True
        or event.payload.get("siblings_drained") is not True
        for event in events
    ):
        _fail(model, "Mandatory Autonomous overflow did not stop after preserving its checkpoint.")


def _assert_continuous_manual_overflow_terminal_after_drain(model: InvariantState) -> None:
    events = [
        event for event in model.events
        if event.event_type == "context_overflow_error"
        and event.payload.get("scope") == "continuous_manual"
    ]
    if not events:
        return
    if any(
        event.payload.get("fatal") is not True
        or event.payload.get("siblings_drained") is not True
        or event.payload.get("terminal_after_drain") is not True
        for event in events
    ):
        _fail(model, "Continuous-manual overflow became terminal before sibling drain.")


def _product_law_checker(observation: str) -> InvariantChecker:
    def check(model: InvariantState) -> None:
        if observation not in model.law_observations:
            if observation in model.law_violations:
                _fail(model, f"Product law {observation!r} was violated without observation.")
            return
        if observation in model.law_violations:
            _fail(model, f"Product law {observation!r} was violated.")
        if model.adverse_order_attempts and (
            model.fenced_adverse_order_attempts != model.adverse_order_attempts
        ):
            _fail(model, "An adverse-order action escaped its generation/lifecycle fence.")
        if model.mutation_attempts and model.atomic_mutations != model.mutation_attempts:
            _fail(model, "A product-law mutation was not atomic.")
    return check


def _assert_proof_verified_after_registration(model: WorkflowModel) -> None:
    for event in model.events:
        if event.event_type == "proof_verified":
            proof_id = str(event.payload.get("proof_id") or "")
            if not proof_id:
                _fail(model, "proof_verified event did not include proof_id.")
            if (
                proof_id not in model.autonomous_proofs
                and proof_id not in model.manual_proofs_active
                and proof_id not in model.manual_proofs_archived
            ):
                _fail(model, f"proof_verified emitted before proof registration: {proof_id!r}.")


def _assert_hosted_desktop_only_routes_unavailable(model: InvariantState) -> None:
    required = {"proof_settings", "update", "pdf", "desktop_oauth"}
    attempted = required & model.hosted_route_attempts
    unavailable = required & model.hosted_route_unavailable
    if attempted != unavailable:
        _fail(model, f"Hosted desktop-only routes were not uniformly unavailable: {sorted(attempted - unavailable)!r}")


def _assert_cli_template_only_after_committed_start(model: InvariantState) -> None:
    if model.cli_templates_after_rejected_start:
        _fail(model, "A rejected or conflicting workflow start saved a CLI start template.")
    if model.cli_templates_saved > model.cli_committed_starts:
        _fail(model, "More CLI start templates were saved than workflow starts committed.")


def _assert_cli_template_credentials_stripped(model: InvariantState) -> None:
    if model.cli_template_credential_leaks:
        _fail(model, "A saved CLI start template kept a credential-shaped field.")


def _assert_cli_hosted_writes_no_artifacts(model: InvariantState) -> None:
    if model.cli_hosted_artifacts_written:
        _fail(model, "Hosted mode wrote a CLI control file or start template.")


def _assert_cli_control_file_owner_lifecycle(model: InvariantState) -> None:
    if model.cli_control_file_written_before_ready:
        _fail(model, "The CLI control file was published before the backend was ready.")
    if model.cli_control_file_foreign_removals:
        _fail(model, "A backend removed a CLI control file owned by another process.")


def _assert_cli_template_replays_into_valid_start(model: InvariantState) -> None:
    if model.cli_template_replays_rejected:
        _fail(model, "A start template saved by a committed start did not replay into a valid start request.")


def _assert_user_prompt_direct_injected(model: WorkflowModel) -> None:
    if not model.prompt_user_direct_injected:
        _fail(model, "User prompt was not direct injected.")


def _assert_validator_excludes_assistant_memory(model: WorkflowModel) -> None:
    if model.validator_prompt_has_assistant_memory:
        _fail(model, "Validator prompt included Assistant memory.")


def _assert_proof_source_context_required(model: WorkflowModel) -> None:
    if model.proof_source_context_required and not model.proof_source_context_present:
        _fail(model, "Proof source context was required but absent.")


def _assert_direct_sources_excluded_from_rag(model: WorkflowModel) -> None:
    if not model.direct_sources_excluded_from_rag:
        _fail(model, "A directly injected source was duplicated into supplemental RAG evidence.")


def _assert_mandatory_source_overflow_visible(model: WorkflowModel) -> None:
    if not model.mandatory_source_overflow_visible:
        _fail(model, "Mandatory source overflow was truncated or hidden by optional RAG context.")


def _assert_pruned_proof_artifacts_preserved(model: InvariantState) -> None:
    required_sets = (
        model.proof_artifacts,
        model.visible_proofs,
        model.exportable_proofs,
        model.graph_proofs,
        model.future_memory_proofs,
        model.syntheticlib_eligible_proofs,
    )
    for proof_id in model.pruned_proof_occurrences:
        if any(proof_id not in values for values in required_sets):
            _fail(model, f"Pruned proof occurrence lost preserved artifact behavior: {proof_id!r}.")


def _assert_owning_run_excludes_pruned_proofs(model: InvariantState) -> None:
    leaked = model.pruned_proof_occurrences & model.owning_run_context_proofs
    missing_future = model.pruned_proof_occurrences - model.future_run_context_proofs
    if leaked:
        _fail(model, f"Owning-run context includes pruned occurrences: {sorted(leaked)!r}.")
    if missing_future:
        _fail(model, f"Future-run memory excludes prior pruned occurrences: {sorted(missing_future)!r}.")


def _assert_validator_gates_automatic_pruning(model: InvariantState) -> None:
    if model.automatic_prune_mutations > min(
        model.automatic_prune_proposals,
        model.validator_prune_acceptances,
    ):
        _fail(model, "Automatic proof pruning mutated state without a valid proposal and Validator acceptance.")


def _assert_semantic_pruning_preserves_unique_routes(model: InvariantState) -> None:
    _assert_validator_gates_automatic_pruning(model)
    _assert_owning_run_excludes_pruned_proofs(model)
    lost_unique_routes = model.unique_route_proofs & model.pruned_proof_occurrences
    if lost_unique_routes:
        _fail(
            model,
            f"Semantic pruning removed unique proof routes: {sorted(lost_unique_routes)!r}.",
        )
    for pruned_id in model.pruned_proof_occurrences:
        supports = model.semantic_prune_supports.get(pruned_id, set())
        if not supports:
            _fail(model, f"Semantic prune lacks retained support provenance: {pruned_id!r}.")
        missing = supports - model.owning_run_context_proofs
        if missing:
            _fail(
                model,
                f"Retained semantic supports left owning-run context: {sorted(missing)!r}.",
            )


def _assert_no_prune_is_valid(model: InvariantState) -> None:
    if model.no_prune_responses and model.no_prune_errors:
        _fail(model, "A valid no-prune response was treated as an error.")


def _assert_pruning_non_blocking(model: InvariantState) -> None:
    if model.pruning_review_pending and model.proof_progress_while_pruning_pending < 1:
        _fail(model, "Proof solving made no progress while pruning review was pending.")


def _assert_prune_commits_lifecycle_fenced(model: InvariantState) -> None:
    if model.stale_prune_commit_attempts and model.stale_prune_mutations:
        _fail(model, "A stale or lifecycle-mismatched prune commit mutated proof state.")


def _assert_context_overflow_truthful(model: InvariantState) -> None:
    if model.pruning_success_from_context_overflow:
        _fail(model, "Candidate-local context overflow was relabeled as pruning success.")
    proof_overflows = [event for event in model.events if event.event_type == "proof_context_overflow"]
    if any(event.payload.get("fatal") is not False for event in proof_overflows):
        _fail(model, "Candidate-local context overflow was not reported as nonfatal/deferred.")


def _assert_continuous_loop_explicit_ownership(model: InvariantState) -> None:
    if not model.continuous_loop_active:
        return
    if model.continuous_loop_hidden_cap is not None:
        _fail(model, "Continuous proof loop has a hidden automatic cap.")
    if model.continuous_no_discovery_limit != 10:
        _fail(model, "Continuous proof loop lacks the documented ten-round no-discovery limit.")
    if not model.continuous_no_discovery_resets_on_candidate:
        _fail(model, "Continuous proof loop does not reset its no-discovery streak after discovery.")
    if not model.continuous_no_discovery_activity_visible:
        _fail(model, "Continuous proof loop does not expose its no-discovery streak.")
    if model.continuous_source_reservations != 1:
        _fail(model, "Continuous proof loop does not own exactly one source reservation.")
    if not model.continuous_stop_available:
        _fail(model, "Continuous proof loop lacks explicit Stop control.")
    if model.continuous_restart_resumable:
        _fail(model, "Manual continuous proof loop exposes removed restart-resume state.")
    if model.continuous_stops_on_no_candidates:
        _fail(model, "Continuous proof loop stops on an empty round before the documented streak limit.")
    if not model.continuous_round_activity_detailed:
        _fail(model, "Continuous proof loop does not expose detailed per-round live activity.")
    if model.continuous_cleanup_leaks:
        _fail(model, "Continuous proof loop leaked lifecycle ownership.")


def _assert_automatic_round_policy_preserved(model: InvariantState) -> None:
    if (model.automatic_round_callers, model.automatic_round_maximum) != (3, 4):
        _fail(model, "Automatic proof caller/count policy changed from x3/current-up-to-four.")
    if not model.automatic_round_stops_on_first_zero:
        _fail(model, "Automatic proof rounds did not stop on the first valid zero-candidate result.")


def _assert_candidate_list_validator_gate(model: InvariantState) -> None:
    if not model.candidate_list_contract_exercised:
        return
    if not model.candidate_list_gate_before_proof_cost:
        _fail(model, "Proof candidates reached proof cost before whole-list validation.")
    if not model.candidate_list_any_novel_accepts:
        _fail(model, "A candidate list with at least one approved novel entry was not accepted.")
    if model.candidate_list_semantic_history_count > 5:
        _fail(model, "Candidate-list semantic rejection memory exceeded five entries.")
    if not model.candidate_list_scope_isolated:
        _fail(model, "Candidate-list review state leaked across a run, source, or round boundary.")
    if not model.candidate_list_activity_complete:
        _fail(model, "Candidate-list review activity omitted review, feedback, or regeneration state.")


def _assert_pruning_occurrence_scoped(model: InvariantState) -> None:
    for occurrences in model.canonical_occurrences.values():
        if len(occurrences) < 2:
            continue
        pruned = occurrences & model.pruned_proof_occurrences
        if pruned and occurrences <= model.pruned_proof_occurrences:
            _fail(model, "Pruning one occurrence also pruned identical occurrences in other runs or sources.")


INVARIANT_CATALOG: tuple[InvariantSpec, ...] = (
    InvariantSpec(
        invariant_id="runtime.single_active_workflow",
        field="runtime_exclusivity",
        crossed_fields=("provider_pause_resume", "workflow_filesystem_state", "websocket_api_contracts"),
        adapters=("model", "real_route", "browser_smoke"),
        checker=_assert_single_active_workflow,
        description="Only one top-level workflow mode may be active at a time.",
    ),
    InvariantSpec(
        invariant_id="runtime.child_tasks_count_as_active",
        field="runtime_exclusivity",
        crossed_fields=("provider_pause_resume", "workflow_filesystem_state", "websocket_api_contracts"),
        adapters=("model", "real_route"),
        checker=_assert_child_tasks_count_as_active,
        description="Pending or background child activity counts as workflow ownership.",
    ),
    InvariantSpec(
        invariant_id="runtime.parent_action_fences_child_outputs",
        field="runtime_exclusivity",
        crossed_fields=("workflow_filesystem_state", "websocket_api_contracts"),
        adapters=("model", "focused_production"),
        checker=_assert_parent_action_fences_child_outputs,
        description="Parent actions fence stale lower-tier child outputs.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.no_lean_when_disabled",
        field="proof_runtime_gating",
        crossed_fields=("allowed_outputs", "provider_pause_resume", "prompt_context"),
        adapters=("model", "focused_production", "real_coordinator"),
        checker=_assert_lean_disabled_means_no_invocations,
        description="Lean proof work must not run when Lean is disabled.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.no_smt_when_disabled",
        field="proof_runtime_gating",
        crossed_fields=("allowed_outputs", "prompt_context"),
        adapters=("model", "focused_production"),
        checker=_assert_smt_disabled_means_no_invocations,
        description="SMT hint generation must not run when SMT is disabled.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.hosted_proof_settings_unavailable",
        field="proof_runtime_gating",
        crossed_fields=("websocket_api_contracts", "allowed_outputs"),
        adapters=("model", "real_route"),
        checker=_assert_hosted_proof_settings_unavailable,
        description="Hosted/generic proof settings routes remain unavailable.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.truncation_is_attempt_failure",
        field="proof_runtime_gating",
        crossed_fields=("provider_pause_resume", "prompt_context"),
        adapters=("model", "focused_production"),
        checker=_assert_truncation_is_attempt_failure,
        description="Provider max-output truncation is a proof attempt failure, not a provider pause.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.candidate_list_validator_gate",
        field="proof_runtime_gating",
        crossed_fields=(
            "provider_pause_resume",
            "workflow_filesystem_state",
            "websocket_api_contracts",
        ),
        adapters=("model", "focused_production", "real_coordinator"),
        checker=_assert_candidate_list_validator_gate,
        description="Every proof round validates the whole candidate list before proof cost, accepts any list with at least one approved novel entry, and forwards only approved candidates.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.candidate_list_autonomous_restart_owned",
        field="proof_runtime_gating",
        crossed_fields=("provider_pause_resume", "workflow_filesystem_state"),
        adapters=("model", "focused_production"),
        checker=_assert_candidate_list_validator_gate,
        description="Autonomous candidate-list approval state durably resumes only for the same run, source, trigger, and round.",
    ),
    InvariantSpec(
        invariant_id="proof_runtime.candidate_list_manual_process_local",
        field="proof_runtime_gating",
        crossed_fields=("runtime_exclusivity", "workflow_filesystem_state"),
        adapters=("model", "focused_production"),
        checker=_assert_candidate_list_validator_gate,
        description="Manual candidate-list approval state is process-local, source-scoped, and cleared at round or terminal cleanup.",
    ),
    InvariantSpec(
        invariant_id="outputs.at_least_one_output_enabled",
        field="allowed_outputs",
        crossed_fields=("proof_runtime_gating",),
        adapters=("model", "real_route", "browser_smoke"),
        checker=_assert_at_least_one_output_enabled,
        description="Workflow starts reject requests with both proof and paper outputs disabled.",
    ),
    InvariantSpec(
        invariant_id="outputs.proofs_only_no_paper_phase",
        field="allowed_outputs",
        crossed_fields=("proof_runtime_gating", "provider_pause_resume", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_proofs_only_never_enters_paper_phase,
        description="Proofs-only autonomous runs must not enter title, paper writing, or paper proof phases.",
    ),
    InvariantSpec(
        invariant_id="outputs.papers_only_skips_proof_work",
        field="allowed_outputs",
        crossed_fields=("proof_runtime_gating", "provider_pause_resume"),
        adapters=("model", "real_coordinator"),
        checker=_assert_papers_only_skips_proof_work,
        description="Papers-only autonomous runs skip proof model work and proof tool execution.",
    ),
    InvariantSpec(
        invariant_id="provider.pause_preserves_checkpoint",
        field="provider_pause_resume",
        crossed_fields=("workflow_filesystem_state", "proof_runtime_gating", "runtime_exclusivity"),
        adapters=("model", "real_coordinator"),
        checker=_assert_provider_pause_preserves_checkpoint,
        description="Provider-credit pauses preserve a resumable checkpoint.",
    ),
    InvariantSpec(
        invariant_id="provider.stop_resume_preserves_pause",
        field="provider_pause_resume",
        crossed_fields=("workflow_filesystem_state", "runtime_exclusivity"),
        adapters=("model", "real_coordinator"),
        checker=_assert_stop_resume_preserves_pause,
        description="Stop/resume during provider pause preserves pause checkpoint state.",
    ),
    InvariantSpec(
        invariant_id="provider.reset_wakes_without_corrupting_checkpoint",
        field="provider_pause_resume",
        crossed_fields=("workflow_filesystem_state", "proof_runtime_gating"),
        adapters=("model", "real_coordinator"),
        checker=_assert_reset_wakes_without_corrupting_checkpoint,
        description="Provider reset wakes paused work without corrupting checkpoint recovery.",
    ),
    InvariantSpec(
        invariant_id="assistant.no_validator_injection",
        field="assistant_memory",
        crossed_fields=("prompt_context", "proof_scope_isolation", "provider_pause_resume"),
        adapters=("model", "focused_production"),
        checker=_assert_assistant_not_injected_into_validators,
        description="Validators must not receive Assistant proof-memory packs.",
    ),
    InvariantSpec(
        invariant_id="assistant.disable_clears_live_pack",
        field="assistant_memory",
        crossed_fields=("prompt_context", "proof_scope_isolation"),
        adapters=("model", "focused_production"),
        checker=_assert_disabled_assistant_has_no_live_pack,
        description="Disabling Session History Memory clears the live Assistant pack.",
    ),
    InvariantSpec(
        invariant_id="assistant.non_blocking_retrieval",
        field="assistant_memory",
        crossed_fields=("prompt_context", "provider_pause_resume"),
        adapters=("model", "focused_production"),
        checker=_assert_assistant_retrieval_non_blocking,
        description="Assistant retrieval is optional and never blocks parent workflow progress.",
    ),
    InvariantSpec(
        invariant_id="assistant.stagnant_pack_backoff_not_shutdown",
        field="assistant_memory",
        crossed_fields=("provider_pause_resume",),
        adapters=("model", "focused_production"),
        checker=_assert_stagnant_pack_backoff_not_shutdown,
        description="Stagnant same-pack retrieval backs off without shutting down the run.",
    ),
    InvariantSpec(
        invariant_id="proof_scope.manual_not_in_autonomous_current",
        field="proof_scope_isolation",
        crossed_fields=("assistant_memory", "workflow_filesystem_state", "websocket_api_contracts"),
        adapters=("model", "real_route", "real_coordinator"),
        checker=_assert_manual_and_autonomous_proofs_are_isolated,
        description="Manual active proofs must not overlap autonomous current-session proofs.",
    ),
    InvariantSpec(
        invariant_id="proof_scope.autonomous_events_not_manual",
        field="proof_scope_isolation",
        crossed_fields=("websocket_api_contracts", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_autonomous_events_not_manual,
        description="Autonomous proof events do not populate manual proof scopes.",
    ),
    InvariantSpec(
        invariant_id="proof_scope.manual_clear_archives_active",
        field="proof_scope_isolation",
        crossed_fields=("workflow_filesystem_state", "assistant_memory"),
        adapters=("model", "real_route", "real_coordinator"),
        checker=_assert_clear_archives_manual_proofs,
        description="Manual clear leaves no active manual proofs in an idle cleared state.",
    ),
    InvariantSpec(
        invariant_id="proof_scope.generated_appendices_stripped_from_prompts",
        field="proof_scope_isolation",
        crossed_fields=("prompt_context", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_generated_appendices_stripped_from_prompts,
        description="Generated proof appendices are stripped from future model-visible source prompts.",
    ),
    InvariantSpec(
        invariant_id="state.clear_removes_active_preserves_history",
        field="workflow_filesystem_state",
        crossed_fields=("proof_scope_isolation", "assistant_memory"),
        adapters=("model", "real_route", "real_coordinator"),
        checker=_assert_clear_removes_active_preserves_history,
        description="Clear removes active runtime state while preserving intended history archives.",
    ),
    InvariantSpec(
        invariant_id="state.completed_brainstorm_no_replay_handoff",
        field="workflow_filesystem_state",
        crossed_fields=("allowed_outputs", "provider_pause_resume"),
        adapters=("model", "focused_production"),
        checker=_assert_completed_brainstorm_no_replay_handoff,
        description="Completed brainstorms with generated papers do not replay proof/paper handoff on resume.",
    ),
    InvariantSpec(
        invariant_id="state.pruned_papers_excluded_from_context",
        field="workflow_filesystem_state",
        crossed_fields=("prompt_context",),
        adapters=("model", "real_route"),
        checker=_assert_pruned_papers_excluded_from_context,
        description="Pruned papers remain history but are excluded from model context.",
    ),
    InvariantSpec(
        invariant_id="state.runtime_roots_are_active_roots",
        field="workflow_filesystem_state",
        crossed_fields=("runtime_exclusivity",),
        adapters=("model", "real_coordinator"),
        checker=_assert_runtime_roots_are_active_roots,
        description="Runtime files resolve under active runtime roots.",
    ),
    InvariantSpec(
        invariant_id="events.frontend_events_include_scope_phase",
        field="websocket_api_contracts",
        crossed_fields=("proof_scope_isolation", "provider_pause_resume"),
        adapters=("model",),
        checker=_assert_frontend_events_include_scope_phase,
        description="Frontend-consumed proof/provider/Assistant/workflow events include scope and phase.",
    ),
    InvariantSpec(
        invariant_id="events.context_overflow_route_identity",
        field="websocket_api_contracts",
        crossed_fields=("provider_pause_resume", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator", "browser_smoke"),
        checker=_assert_context_overflow_route_identity,
        description="Context-overflow activity identifies configured and effective model routes.",
    ),
    InvariantSpec(
        invariant_id="events.context_overflow_persists_across_reload",
        field="websocket_api_contracts",
        crossed_fields=("workflow_filesystem_state",),
        adapters=("model", "real_coordinator", "browser_smoke"),
        checker=_assert_context_overflow_persists_across_reload,
        description="Fatal context-overflow metadata survives the workflow's persistence and reload path.",
    ),
    InvariantSpec(
        invariant_id="events.context_overflow_terminal_stop_once",
        field="websocket_api_contracts",
        crossed_fields=("runtime_exclusivity", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator", "browser_smoke"),
        checker=_assert_context_overflow_terminal_stop_once,
        description="A fatal context overflow produces one terminal workflow-stop activity.",
    ),
    InvariantSpec(
        invariant_id="events.proof_context_overflow_nonfatal",
        field="websocket_api_contracts",
        crossed_fields=("proof_runtime_gating", "provider_pause_resume"),
        adapters=("model", "real_coordinator", "browser_smoke"),
        checker=_assert_proof_context_overflow_nonfatal,
        description="Candidate-local proof context overflow is scoped, identified, and nonfatal.",
    ),
    InvariantSpec(
        invariant_id="events.autonomous_mandatory_overflow_checkpoint_preserved",
        field="websocket_api_contracts",
        crossed_fields=("proof_runtime_gating", "workflow_filesystem_state", "runtime_exclusivity"),
        adapters=("model", "focused_production"),
        checker=_assert_autonomous_mandatory_overflow_preserves_checkpoint,
        description="Mandatory Autonomous proof overflow drains siblings, preserves its checkpoint, and terminates.",
    ),
    InvariantSpec(
        invariant_id="events.continuous_manual_overflow_terminal_after_drain",
        field="websocket_api_contracts",
        crossed_fields=("continuous_proof_loop", "runtime_exclusivity"),
        adapters=("model", "real_route"),
        checker=_assert_continuous_manual_overflow_terminal_after_drain,
        description="Continuous-manual mandatory overflow becomes terminal only after sibling drain.",
    ),
    InvariantSpec(
        invariant_id="events.proof_verified_after_registration",
        field="websocket_api_contracts",
        crossed_fields=("proof_scope_isolation",),
        adapters=("model", "focused_production"),
        checker=_assert_proof_verified_after_registration,
        description="proof_verified emits only after proof registration or reuse and includes proof_id.",
    ),
    InvariantSpec(
        invariant_id="api.hosted_desktop_only_routes_unavailable",
        field="websocket_api_contracts",
        crossed_fields=("proof_runtime_gating", "runtime_exclusivity"),
        adapters=("model", "browser_smoke"),
        checker=_assert_hosted_desktop_only_routes_unavailable,
        description="Hosted/generic routes report desktop-only behavior unavailable.",
    ),
    InvariantSpec(
        invariant_id="prompt.user_prompt_direct_injected",
        field="prompt_context",
        crossed_fields=("assistant_memory", "proof_runtime_gating"),
        adapters=("model", "focused_production"),
        checker=_assert_user_prompt_direct_injected,
        description="User prompt remains direct injected where required.",
    ),
    InvariantSpec(
        invariant_id="prompt.validator_excludes_assistant_memory",
        field="prompt_context",
        crossed_fields=("assistant_memory",),
        adapters=("model", "focused_production"),
        checker=_assert_validator_excludes_assistant_memory,
        description="Validator prompts exclude Assistant proof-memory packs.",
    ),
    InvariantSpec(
        invariant_id="prompt.proof_source_context_required",
        field="prompt_context",
        crossed_fields=("proof_runtime_gating",),
        adapters=("model", "focused_production"),
        checker=_assert_proof_source_context_required,
        description="Proof formalization receives mandatory source context or fails visibly.",
    ),
    InvariantSpec(
        invariant_id="prompt.direct_sources_excluded_from_rag",
        field="prompt_context",
        crossed_fields=("workflow_filesystem_state",),
        adapters=("model", "real_coordinator"),
        checker=_assert_direct_sources_excluded_from_rag,
        description="Directly injected sources are excluded from supplemental RAG evidence.",
    ),
    InvariantSpec(
        invariant_id="prompt.mandatory_source_overflow_fails_visible",
        field="prompt_context",
        crossed_fields=("proof_runtime_gating", "websocket_api_contracts"),
        adapters=("model", "real_coordinator"),
        checker=_assert_mandatory_source_overflow_visible,
        description="Mandatory source overflow fails visibly before model calls or RAG substitution.",
    ),
    InvariantSpec(
        invariant_id="prompt.generated_appendices_stripped",
        field="prompt_context",
        crossed_fields=("proof_scope_isolation",),
        adapters=("model", "real_coordinator"),
        checker=_assert_generated_appendices_stripped_from_prompts,
        description="Model-visible paper and brainstorm source reads strip generated proof appendices.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.artifacts_and_future_memory_preserved",
        field="proof_pruning",
        crossed_fields=("proof_scope_isolation", "workflow_filesystem_state", "assistant_memory"),
        adapters=("model", "focused_production", "real_coordinator"),
        checker=_assert_pruned_proof_artifacts_preserved,
        description="Pruning preserves proof artifacts, visibility, exports, graph links, future memory, and SyntheticLib eligibility.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.owning_run_context_excludes_pruned",
        field="proof_pruning",
        crossed_fields=("prompt_context", "assistant_memory", "proof_scope_isolation"),
        adapters=("model", "real_coordinator"),
        checker=_assert_owning_run_excludes_pruned_proofs,
        description="Owning-run model context excludes pruned occurrences while future runs may retrieve them.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.validator_gates_automatic_mutation",
        field="proof_pruning",
        crossed_fields=("provider_pause_resume", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_validator_gates_automatic_pruning,
        description="Automatic pruning requires a valid proposal and independent Validator acceptance.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.semantic_distinct_review_preserves_unique_routes",
        field="proof_pruning",
        crossed_fields=("prompt_context", "proof_scope_isolation", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_semantic_pruning_preserves_unique_routes,
        description="Distinct proofs are pruned only through bounded semantic evidence and independent validation while unique routes remain protected.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.no_prune_is_valid",
        field="proof_pruning",
        crossed_fields=("provider_pause_resume",),
        adapters=("model", "focused_production", "real_coordinator"),
        checker=_assert_no_prune_is_valid,
        description="A valid no-prune result causes no mutation and is not an error.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.review_non_blocking",
        field="proof_pruning",
        crossed_fields=("proof_runtime_gating", "provider_pause_resume"),
        adapters=("model", "focused_production", "real_coordinator"),
        checker=_assert_pruning_non_blocking,
        description="Proof solving and later rounds continue while pruning model review is pending.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.commit_lifecycle_fenced",
        field="proof_pruning",
        crossed_fields=("runtime_exclusivity", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_prune_commits_lifecycle_fenced,
        description="Stop, Clear, run, generation, revision, hash, and snapshot mismatches prevent prune mutation.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.context_overflow_truthful",
        field="proof_pruning",
        crossed_fields=("websocket_api_contracts", "proof_runtime_gating"),
        adapters=("model", "real_coordinator"),
        checker=_assert_context_overflow_truthful,
        description="Candidate-local overflow remains nonfatal/deferred and is never reported as pruning success.",
    ),
    InvariantSpec(
        invariant_id="proof_loop.continuous_explicit_ownership",
        field="continuous_proof_loop",
        crossed_fields=("runtime_exclusivity", "workflow_filesystem_state", "provider_pause_resume"),
        adapters=("model", "real_route", "real_coordinator"),
        checker=_assert_continuous_loop_explicit_ownership,
        description="Continuous manual proof loops use a visible ten-consecutive-round no-discovery limit that resets on discovery, remain explicitly stoppable with no restart-resume state, and clean up one reservation.",
    ),
    InvariantSpec(
        invariant_id="proof_loop.automatic_round_policy_preserved",
        field="continuous_proof_loop",
        crossed_fields=("proof_runtime_gating", "workflow_filesystem_state"),
        adapters=("model", "real_coordinator"),
        checker=_assert_automatic_round_policy_preserved,
        description="Autonomous proof rounds use proofs-only max 4, combined brainstorm max 2, completed-paper max 1, and first-valid-zero exit.",
    ),
    InvariantSpec(
        invariant_id="proof_pruning.occurrence_scope_isolated",
        field="proof_pruning",
        crossed_fields=("proof_scope_isolation", "assistant_memory"),
        adapters=("model", "real_coordinator"),
        checker=_assert_pruning_occurrence_scoped,
        description="Pruning one occurrence does not affect canonical matches in other runs or sources.",
    ),
    InvariantSpec("solution_path.activation_review_fenced", "solution_path", ("workflow_filesystem_state", "runtime_exclusivity"), ("model", "focused_production"), _product_law_checker("solution_path.activation_review_fenced"), "Solution paths activate at the parent-owned threshold and apply only reviewed generation-fenced revisions."),
    InvariantSpec("proof_competition.secondary_after_primary_exhaustion", "proof_competition", ("proof_runtime_gating", "provider_pause_resume"), ("model", "focused_production"), _product_law_checker("proof_competition.secondary_after_primary_exhaustion"), "Autonomous secondary formalizers start only after predecessor exhaustion and never after Lean success."),
    InvariantSpec("provider.exact_role_and_cooldown_scope", "provider_routing", ("provider_pause_resume", "runtime_exclusivity"), ("model", "focused_production"), _product_law_checker("provider.exact_role_and_cooldown_scope"), "Provider calls require exact configured role identity and provider-wide cooldown remains correctly scoped."),
    InvariantSpec("feedback_projection.newest_five_whole", "feedback_projection", ("prompt_context", "provider_pause_resume"), ("model", "focused_production"), _product_law_checker("feedback_projection.newest_five_whole"), "Model feedback retains at most the newest five whole entries and never drops the newest."),
    InvariantSpec("bulk_mutation.atomic_revision_fenced", "bulk_mutation", ("workflow_filesystem_state", "proof_scope_isolation"), ("model", "focused_production"), _product_law_checker("bulk_mutation.atomic_revision_fenced"), "Bulk proof and paper mutations publish all-or-none under revision and occurrence fences."),
    InvariantSpec("runtime_root.single_owner_bound_paths", "runtime_root_ownership", ("runtime_exclusivity", "workflow_filesystem_state"), ("model", "focused_production"), _product_law_checker("runtime_root.single_owner_bound_paths"), "One backend owns each active runtime root and all mutable paths rebind atomically."),
    InvariantSpec("proof_run.identity_generation_fenced", "proof_run_identity", ("websocket_api_contracts", "workflow_filesystem_state"), ("model", "focused_production", "real_route"), _product_law_checker("proof_run.identity_generation_fenced"), "Proof-run discovery and controls reconcile by run identity and lifecycle generation."),
    InvariantSpec("proof_framing.allowed_outputs_gate", "proof_framing", ("allowed_outputs", "proof_runtime_gating"), ("model", "focused_production"), _product_law_checker("proof_framing.allowed_outputs_gate"), "Autonomous proof framing runs when proofs are allowed and is absent when proofs are disabled."),
    InvariantSpec("sleep.unique_owner_released", "sleep_ownership", ("runtime_exclusivity", "workflow_filesystem_state"), ("model", "focused_production"), _product_law_checker("sleep.unique_owner_released"), "Top-level and manual-proof sleep owners are unique and released by terminal cleanup."),
    InvariantSpec("supercharge_creativity.routing_separation", "answer_wrappers", ("prompt_context", "provider_pause_resume"), ("model", "focused_production"), _product_law_checker("supercharge_creativity.routing_separation"), "Supercharge wraps answers while creativity only steers eligible brainstorm prompts."),
    InvariantSpec("proof_novelty.group_atomic_same_run", "group_novelty", ("proof_scope_isolation", "prompt_context"), ("model", "focused_production"), _product_law_checker("proof_novelty.group_atomic_same_run"), "Group novelty uses a complete finite same-run member set and injects it atomically."),
    InvariantSpec("leanoj.parent_control_generation_fences_children", "leanoj_parent_control", ("runtime_exclusivity", "workflow_filesystem_state"), ("model", "focused_production"), _product_law_checker("leanoj.parent_control_generation_fences_children"), "LeanOJ Skip and Force advance control generation before stale child commits."),
    InvariantSpec("model_output.contract_failure_not_semantic", "model_output_contract", ("provider_pause_resume", "websocket_api_contracts"), ("model", "focused_production"), _product_law_checker("model_output.contract_failure_not_semantic"), "Model-output contract failures are typed, name the failing item and field, and never become semantic rejections, provider waits, or silent decisions; submitter output still returns to its own feedback."),
    InvariantSpec("model_output.normalizations_visible_and_guarded", "model_output_contract", ("websocket_api_contracts", "prompt_context"), ("model", "focused_production"), _product_law_checker("model_output.normalizations_visible_and_guarded"), "Only guarded stray-character, trailing-comma, and repairable free-text key-label repairs are applied, never to protected or truncated content, and each applied repair is published as route-identified model_output_normalized activity."),
    InvariantSpec("proof_novelty.collapsed_hypotheses_stored_not_novel", "hypothesis_novelty", ("proof_scope_isolation", "prompt_context"), ("model", "focused_production"), _product_law_checker("proof_novelty.collapsed_hypotheses_stored_not_novel"), "A Lean-verified theorem whose hypotheses are contradictory or confined to an already-solved case is still stored but rated not_novel standalone, never discarded; a Lean-proved contradiction always wins, and a malformed or unreasoned hypothesis status never fails or changes the primary novelty decision."),
    # Append-only Live Activity Assurance laws.
    InvariantSpec("live_activity.provider_retry_each_wait_visible", "websocket_api_contracts", ("provider_pause_resume", "provider_routing"), ("model", "focused_production", "browser_smoke"), _assert_provider_retry_waits_visible, "Every actual provider retry wait emits additive Live Activity with provider, role/model, attempt, and wait duration."),
    InvariantSpec("live_activity.provider_retry_identity_stable", "websocket_api_contracts", ("provider_pause_resume", "workflow_filesystem_state"), ("model", "focused_production"), _assert_provider_retry_identity_stable, "Retry attempts have distinct event identities while retaining one stable correlation identity."),
    InvariantSpec("live_activity.provider_retry_secret_safe", "websocket_api_contracts", ("provider_routing", "workflow_filesystem_state"), ("model", "focused_production"), _assert_provider_retry_activity_secret_safe, "Provider retry activity exposes only bounded secret-redacted error detail."),
    InvariantSpec("live_activity.provider_retry_persists_reload", "websocket_api_contracts", ("workflow_filesystem_state", "provider_pause_resume"), ("model", "focused_production", "browser_smoke"), _assert_provider_retry_activity_persists, "Provider retry Live Activity remains available after browser reload without collapsing distinct attempts."),
    InvariantSpec("live_activity.all_retry_wait_sources_accounted", "websocket_api_contracts", ("provider_routing", "provider_pause_resume"), ("model", "focused_production", "real_coordinator"), _assert_all_retry_wait_sources_accounted, "Provider-adapter, manager, workflow, timed-cooldown, and free-model retry waits all use the assured Live Activity path."),
    InvariantSpec("live_activity.provider_error_route_identity", "websocket_api_contracts", ("provider_routing", "provider_pause_resume"), ("model", "focused_production", "browser_smoke"), _assert_provider_error_route_identity, "Every provider/API-error activity line names workflow mode, role, model, provider, and OpenRouter host routing in fields and its rendered message."),
    InvariantSpec("live_activity.provider_error_sources_route_attributed", "websocket_api_contracts", ("provider_routing", "provider_pause_resume"), ("model", "real_coordinator"), _assert_provider_error_sources_route_attributed, "Every production provider-error activity source is syntactically route-attributed or explicitly exempt."),
    # Append-only desktop `moto` CLI control-surface laws.
    InvariantSpec("cli_control.start_template_only_after_committed_start", "cli_control_surface", ("runtime_exclusivity", "workflow_filesystem_state"), ("model", "real_route"), _assert_cli_template_only_after_committed_start, "A workflow start saves its CLI start template only after the start commits; rejected or conflicting starts save nothing."),
    InvariantSpec("cli_control.start_template_credentials_stripped", "cli_control_surface", ("workflow_filesystem_state", "websocket_api_contracts"), ("model", "real_route"), _assert_cli_template_credentials_stripped, "Saved CLI start templates never keep credential-shaped fields."),
    InvariantSpec("cli_control.hosted_writes_no_artifacts", "cli_control_surface", ("websocket_api_contracts", "workflow_filesystem_state"), ("model", "real_route"), _assert_cli_hosted_writes_no_artifacts, "Hosted generic mode never writes the CLI control file or start templates."),
    InvariantSpec("cli_control.control_file_owner_lifecycle", "cli_control_surface", ("runtime_exclusivity", "workflow_filesystem_state"), ("model", "focused_production"), _assert_cli_control_file_owner_lifecycle, "The CLI control file is published once the backend is ready and removed only by the process that owns it."),
    InvariantSpec("cli_control.template_replays_into_valid_start", "cli_control_surface", ("websocket_api_contracts", "runtime_exclusivity"), ("model", "real_route"), _assert_cli_template_replays_into_valid_start, "A template saved by a committed start replays through the CLI into a request the same start route accepts."),
)


INVARIANTS_BY_ID = {spec.invariant_id: spec for spec in INVARIANT_CATALOG}
FIRST_BUILD_INVARIANT_IDS = frozenset(INVARIANTS_BY_ID)
FIRST_BUILD_FIELDS = frozenset(spec.field for spec in INVARIANT_CATALOG)


def get_invariant(invariant_id: str) -> InvariantSpec:
    return INVARIANTS_BY_ID[invariant_id]


def assert_invariant(model: InvariantState, invariant_id: str) -> None:
    get_invariant(invariant_id).checker(model)
    record_checker_assertion(invariant_id, model)


def assert_all_catalog_invariants(model: InvariantState) -> None:
    for spec in INVARIANT_CATALOG:
        spec.checker(model)


def invariant_ids_for_adapter(adapter: AdapterType) -> set[str]:
    return {spec.invariant_id for spec in INVARIANT_CATALOG if adapter in spec.adapters}
