from __future__ import annotations

import pytest

from tests.workflow_harness.actions import (
    attempt_disabled_lean_checkpoint,
    assistant_retrieve_non_blocking,
    assistant_stagnant_pack_backoff,
    clear,
    complete_brainstorm,
    complete_brainstorm_with_generated_paper,
    complete_topic_exploration,
    disable_session_history,
    emit_context_overflow_contract_events,
    emit_frontend_scoped_event,
    emit_registered_proof_verified,
    exercise_candidate_list_validator_contract,
    exercise_current_product_laws,
    exercise_live_activity_assurance,
    exercise_overflow_lifecycle_contracts,
    exercise_proof_pruning_and_continuous_contracts,
    force_paper_writing,
    prepare_prompt_context,
    prepare_validator_prompt_with_live_assistant,
    prune_paper,
    reject_mandatory_source_overflow,
    refresh_assistant_pack,
    reset_credit,
    resolve_runtime_path,
    resume,
    resume_completed_brainstorm,
    run_actions,
    run_manual_proof_check,
    run_smt_hint_generation,
    simulate_credit_exhaustion,
    simulate_provider_output_truncation,
    start_autonomous_papers_and_proofs,
    start_autonomous_papers_only,
    start_autonomous_no_outputs,
    start_autonomous_proofs_only,
    start_child_task,
    start_manual_compiler,
    stop,
    stale_child_output_arrives_after_parent_action,
    try_hosted_desktop_only_route,
    verify_rag_source_exclusion,
    cli_start_manual_aggregator,
    cli_replay_saved_template,
    exercise_cli_control_surface,
)
from tests.workflow_harness.invariant_catalog import (
    FIRST_BUILD_FIELDS,
    INVARIANT_CATALOG,
    INVARIANTS_BY_ID,
    assert_invariant,
    invariant_ids_for_adapter,
)
from tests.workflow_harness.model import WorkflowEvent, WorkflowMode, WorkflowModel, WorkflowPhase


EXPECTED_FIRST_BUILD_FIELDS = {
    "runtime_exclusivity",
    "proof_runtime_gating",
    "allowed_outputs",
    "provider_pause_resume",
    "assistant_memory",
    "proof_scope_isolation",
}

PLAN2_INVARIANT_IDS = {
    "runtime.single_active_workflow",
    "runtime.child_tasks_count_as_active",
    "runtime.parent_action_fences_child_outputs",
    "proof_runtime.no_lean_when_disabled",
    "proof_runtime.no_smt_when_disabled",
    "proof_runtime.hosted_proof_settings_unavailable",
    "proof_runtime.truncation_is_attempt_failure",
    "proof_runtime.candidate_list_validator_gate",
    "proof_runtime.candidate_list_autonomous_restart_owned",
    "proof_runtime.candidate_list_manual_process_local",
    "outputs.at_least_one_output_enabled",
    "outputs.proofs_only_no_paper_phase",
    "outputs.papers_only_skips_proof_work",
    "provider.pause_preserves_checkpoint",
    "provider.stop_resume_preserves_pause",
    "provider.reset_wakes_without_corrupting_checkpoint",
    "assistant.no_validator_injection",
    "assistant.disable_clears_live_pack",
    "assistant.non_blocking_retrieval",
    "assistant.stagnant_pack_backoff_not_shutdown",
    "proof_scope.manual_not_in_autonomous_current",
    "proof_scope.autonomous_events_not_manual",
    "proof_scope.manual_clear_archives_active",
    "proof_scope.generated_appendices_stripped_from_prompts",
    "state.clear_removes_active_preserves_history",
    "state.completed_brainstorm_no_replay_handoff",
    "state.pruned_papers_excluded_from_context",
    "state.runtime_roots_are_active_roots",
    "events.frontend_events_include_scope_phase",
    "events.context_overflow_route_identity",
    "events.context_overflow_persists_across_reload",
    "events.context_overflow_terminal_stop_once",
    "events.proof_context_overflow_nonfatal",
    "events.autonomous_mandatory_overflow_checkpoint_preserved",
    "events.continuous_manual_overflow_terminal_after_drain",
    "events.proof_verified_after_registration",
    "api.hosted_desktop_only_routes_unavailable",
    "prompt.user_prompt_direct_injected",
    "prompt.validator_excludes_assistant_memory",
    "prompt.proof_source_context_required",
    "prompt.direct_sources_excluded_from_rag",
    "prompt.mandatory_source_overflow_fails_visible",
    "prompt.generated_appendices_stripped",
    "proof_pruning.artifacts_and_future_memory_preserved",
    "proof_pruning.owning_run_context_excludes_pruned",
    "proof_pruning.validator_gates_automatic_mutation",
    "proof_pruning.semantic_distinct_review_preserves_unique_routes",
    "proof_pruning.no_prune_is_valid",
    "proof_pruning.review_non_blocking",
    "proof_pruning.commit_lifecycle_fenced",
    "proof_pruning.context_overflow_truthful",
    "proof_loop.continuous_explicit_ownership",
    "proof_loop.automatic_round_policy_preserved",
    "proof_pruning.occurrence_scope_isolated",
    "solution_path.activation_review_fenced",
    "proof_competition.secondary_after_primary_exhaustion",
    "provider.exact_role_and_cooldown_scope",
    "feedback_projection.newest_five_whole",
    "bulk_mutation.atomic_revision_fenced",
    "runtime_root.single_owner_bound_paths",
    "proof_run.identity_generation_fenced",
    "proof_framing.allowed_outputs_gate",
    "sleep.unique_owner_released",
    "supercharge_creativity.routing_separation",
    "proof_novelty.group_atomic_same_run",
    "leanoj.parent_control_generation_fences_children",
    "model_output.contract_failure_not_semantic",
    "model_output.normalizations_visible_and_guarded",
    "proof_novelty.collapsed_hypotheses_stored_not_novel",
    "live_activity.provider_retry_each_wait_visible",
    "live_activity.provider_retry_identity_stable",
    "live_activity.provider_retry_secret_safe",
    "live_activity.provider_retry_persists_reload",
    "live_activity.all_retry_wait_sources_accounted",
    "live_activity.provider_error_route_identity",
    "live_activity.provider_error_sources_route_attributed",
    "cli_control.start_template_only_after_committed_start",
    "cli_control.start_template_credentials_stripped",
    "cli_control.hosted_writes_no_artifacts",
    "cli_control.control_file_owner_lifecycle",
    "cli_control.template_replays_into_valid_start",
}


SCENARIOS_BY_INVARIANT = {
    "runtime.single_active_workflow": [start_autonomous_papers_and_proofs],
    "runtime.child_tasks_count_as_active": [start_autonomous_papers_and_proofs, start_child_task],
    "runtime.parent_action_fences_child_outputs": [
        start_autonomous_papers_and_proofs,
        complete_topic_exploration,
        start_child_task,
        force_paper_writing,
        stale_child_output_arrives_after_parent_action,
    ],
    "proof_runtime.no_lean_when_disabled": [
        start_autonomous_papers_only,
        attempt_disabled_lean_checkpoint,
    ],
    "proof_runtime.no_smt_when_disabled": [
        start_autonomous_papers_and_proofs,
        run_smt_hint_generation,
    ],
    "proof_runtime.hosted_proof_settings_unavailable": [try_hosted_desktop_only_route],
    "proof_runtime.truncation_is_attempt_failure": [simulate_provider_output_truncation],
    "proof_runtime.candidate_list_validator_gate": [
        exercise_candidate_list_validator_contract,
    ],
    "proof_runtime.candidate_list_autonomous_restart_owned": [
        exercise_candidate_list_validator_contract,
    ],
    "proof_runtime.candidate_list_manual_process_local": [
        exercise_candidate_list_validator_contract,
    ],
    "outputs.at_least_one_output_enabled": [start_autonomous_no_outputs],
    "outputs.proofs_only_no_paper_phase": [
        start_autonomous_proofs_only,
        complete_topic_exploration,
        complete_brainstorm,
    ],
    "outputs.papers_only_skips_proof_work": [
        start_autonomous_papers_only,
        complete_topic_exploration,
        complete_brainstorm,
    ],
    "provider.pause_preserves_checkpoint": [
        start_autonomous_papers_and_proofs,
        complete_topic_exploration,
        simulate_credit_exhaustion,
        complete_brainstorm,
        stop,
        resume,
    ],
    "provider.stop_resume_preserves_pause": [
        start_autonomous_papers_and_proofs,
        complete_topic_exploration,
        simulate_credit_exhaustion,
        complete_brainstorm,
    ],
    "provider.reset_wakes_without_corrupting_checkpoint": [
        start_autonomous_papers_and_proofs,
        complete_topic_exploration,
        simulate_credit_exhaustion,
        complete_brainstorm,
        reset_credit,
    ],
    "assistant.no_validator_injection": [
        start_autonomous_papers_and_proofs,
        refresh_assistant_pack,
        prepare_validator_prompt_with_live_assistant,
    ],
    "assistant.disable_clears_live_pack": [
        start_autonomous_papers_and_proofs,
        refresh_assistant_pack,
        disable_session_history,
    ],
    "assistant.non_blocking_retrieval": [
        start_autonomous_papers_and_proofs,
        assistant_retrieve_non_blocking,
    ],
    "assistant.stagnant_pack_backoff_not_shutdown": [
        start_autonomous_papers_and_proofs,
        assistant_stagnant_pack_backoff,
    ],
    "proof_scope.manual_not_in_autonomous_current": [
        start_manual_compiler,
        run_manual_proof_check,
    ],
    "proof_scope.autonomous_events_not_manual": [
        start_autonomous_papers_and_proofs,
        complete_topic_exploration,
        emit_registered_proof_verified,
    ],
    "proof_scope.manual_clear_archives_active": [
        start_manual_compiler,
        run_manual_proof_check,
        clear,
    ],
    "proof_scope.generated_appendices_stripped_from_prompts": [prepare_prompt_context],
    "state.clear_removes_active_preserves_history": [
        start_manual_compiler,
        run_manual_proof_check,
        clear,
    ],
    "state.completed_brainstorm_no_replay_handoff": [
        complete_brainstorm_with_generated_paper,
        resume_completed_brainstorm,
    ],
    "state.pruned_papers_excluded_from_context": [prune_paper],
    "state.runtime_roots_are_active_roots": [resolve_runtime_path],
    "events.frontend_events_include_scope_phase": [
        start_autonomous_papers_and_proofs,
        emit_frontend_scoped_event,
    ],
    "events.context_overflow_route_identity": [emit_context_overflow_contract_events],
    "events.context_overflow_persists_across_reload": [emit_context_overflow_contract_events],
    "events.context_overflow_terminal_stop_once": [emit_context_overflow_contract_events],
    "events.proof_context_overflow_nonfatal": [exercise_overflow_lifecycle_contracts],
    "events.autonomous_mandatory_overflow_checkpoint_preserved": [
        exercise_overflow_lifecycle_contracts
    ],
    "events.continuous_manual_overflow_terminal_after_drain": [
        exercise_overflow_lifecycle_contracts
    ],
    "events.proof_verified_after_registration": [
        start_autonomous_papers_and_proofs,
        emit_registered_proof_verified,
    ],
    "api.hosted_desktop_only_routes_unavailable": [try_hosted_desktop_only_route],
    "cli_control.start_template_only_after_committed_start": [
        cli_start_manual_aggregator,
        cli_start_manual_aggregator,
    ],
    "cli_control.start_template_credentials_stripped": [
        cli_start_manual_aggregator,
        cli_replay_saved_template,
    ],
    "cli_control.hosted_writes_no_artifacts": [exercise_cli_control_surface],
    "cli_control.control_file_owner_lifecycle": [exercise_cli_control_surface],
    "cli_control.template_replays_into_valid_start": [
        cli_start_manual_aggregator,
        cli_replay_saved_template,
    ],
    "prompt.user_prompt_direct_injected": [prepare_prompt_context],
    "prompt.validator_excludes_assistant_memory": [prepare_prompt_context],
    "prompt.proof_source_context_required": [prepare_prompt_context],
    "prompt.direct_sources_excluded_from_rag": [verify_rag_source_exclusion],
    "prompt.mandatory_source_overflow_fails_visible": [reject_mandatory_source_overflow],
    "prompt.generated_appendices_stripped": [prepare_prompt_context],
    "proof_pruning.artifacts_and_future_memory_preserved": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.owning_run_context_excludes_pruned": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.validator_gates_automatic_mutation": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.semantic_distinct_review_preserves_unique_routes": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.no_prune_is_valid": [exercise_proof_pruning_and_continuous_contracts],
    "proof_pruning.review_non_blocking": [exercise_proof_pruning_and_continuous_contracts],
    "proof_pruning.commit_lifecycle_fenced": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.context_overflow_truthful": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_loop.continuous_explicit_ownership": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_loop.automatic_round_policy_preserved": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    "proof_pruning.occurrence_scope_isolated": [
        exercise_proof_pruning_and_continuous_contracts
    ],
    **{
        invariant_id: [exercise_live_activity_assurance]
        for invariant_id in (
            "live_activity.provider_retry_each_wait_visible",
            "live_activity.provider_retry_identity_stable",
            "live_activity.provider_retry_secret_safe",
            "live_activity.provider_retry_persists_reload",
            "live_activity.all_retry_wait_sources_accounted",
            "live_activity.provider_error_route_identity",
            "live_activity.provider_error_sources_route_attributed",
        )
    },
    **{
        invariant_id: [exercise_current_product_laws]
        for invariant_id in (
            "solution_path.activation_review_fenced",
            "proof_competition.secondary_after_primary_exhaustion",
            "provider.exact_role_and_cooldown_scope",
            "feedback_projection.newest_five_whole",
            "bulk_mutation.atomic_revision_fenced",
            "runtime_root.single_owner_bound_paths",
            "proof_run.identity_generation_fenced",
            "proof_framing.allowed_outputs_gate",
            "sleep.unique_owner_released",
            "supercharge_creativity.routing_separation",
            "proof_novelty.group_atomic_same_run",
            "leanoj.parent_control_generation_fences_children",
            "model_output.contract_failure_not_semantic",
            "model_output.normalizations_visible_and_guarded",
            "proof_novelty.collapsed_hypotheses_stored_not_novel",
        )
    },
}


def _make_invariant_violation(model: WorkflowModel, invariant_id: str) -> None:
    model.record("inject_invariant_violation", invariant_id=invariant_id)
    if invariant_id == "runtime.single_active_workflow":
        model.active_owners = {WorkflowMode.AUTONOMOUS, WorkflowMode.LEANOJ}
    elif invariant_id == "runtime.child_tasks_count_as_active":
        model.pending_child_tasks = 1
    elif invariant_id == "runtime.parent_action_fences_child_outputs":
        model.stale_child_outputs_fenced = False
    elif invariant_id == "proof_runtime.no_lean_when_disabled":
        model.lean.blocked_invocations = 1
    elif invariant_id == "proof_runtime.no_smt_when_disabled":
        model.smt.blocked_invocations = 1
    elif invariant_id == "proof_runtime.hosted_proof_settings_unavailable":
        model.hosted_desktop_route_attempted = True
        model.hosted_desktop_route_unavailable = False
    elif invariant_id == "proof_runtime.truncation_is_attempt_failure":
        model.truncation_failures = model.provider_pause_from_truncation = 1
    elif invariant_id in {
        "proof_runtime.candidate_list_validator_gate",
        "proof_runtime.candidate_list_autonomous_restart_owned",
        "proof_runtime.candidate_list_manual_process_local",
    }:
        model.candidate_list_contract_exercised = True
        model.candidate_list_gate_before_proof_cost = False
    elif invariant_id == "outputs.at_least_one_output_enabled":
        model.allow_mathematical_proofs = model.allow_research_papers = False
    elif invariant_id == "outputs.proofs_only_no_paper_phase":
        model.mode = WorkflowMode.AUTONOMOUS
        model.allow_mathematical_proofs = True
        model.allow_research_papers = False
        model.phase = WorkflowPhase.PAPER_WRITING
    elif invariant_id == "outputs.papers_only_skips_proof_work":
        model.mode = WorkflowMode.AUTONOMOUS
        model.allow_mathematical_proofs = False
        model.lean.invocations = 1
    elif invariant_id == "provider.pause_preserves_checkpoint":
        model.phase = WorkflowPhase.PAUSED
        model.checkpoint = {"paused": True}
    elif invariant_id == "provider.stop_resume_preserves_pause":
        model.checkpoint = {"paused": True, "stopped": True}
    elif invariant_id == "provider.reset_wakes_without_corrupting_checkpoint":
        model.provider.pause_count = 1
        model.checkpoint = {"paused": False}
    elif invariant_id in {"assistant.no_validator_injection", "prompt.validator_excludes_assistant_memory"}:
        if invariant_id.startswith("assistant."):
            model.assistant.validator_injections = 1
        else:
            model.validator_prompt_has_assistant_memory = True
    elif invariant_id == "assistant.disable_clears_live_pack":
        model.assistant.enabled = False
        model.assistant.live_pack = ("stale-proof",)
    elif invariant_id == "assistant.non_blocking_retrieval":
        model.assistant.blocked_parent_count = 1
    elif invariant_id == "assistant.stagnant_pack_backoff_not_shutdown":
        model.assistant.stagnant_backoff_count = model.assistant.shutdown_count = 1
    elif invariant_id == "proof_scope.manual_not_in_autonomous_current":
        model.autonomous_proofs = model.manual_proofs_active = {"same-proof"}
    elif invariant_id == "proof_scope.autonomous_events_not_manual":
        model.events.append(WorkflowEvent("proof_verified", {"scope": "manual", "proof_id": "auto-proof"}))
    elif invariant_id == "proof_scope.manual_clear_archives_active":
        model.manual_proofs_before_clear = {"manual-proof"}
    elif invariant_id in {
        "proof_scope.generated_appendices_stripped_from_prompts",
        "prompt.generated_appendices_stripped",
    }:
        model.generated_appendices_stripped = False
    elif invariant_id == "state.clear_removes_active_preserves_history":
        model.active_state_cleared = True
        model.history_preserved = False
    elif invariant_id == "state.completed_brainstorm_no_replay_handoff":
        model.completed_brainstorm_generated_paper = model.replayed_completed_brainstorm_handoff = True
    elif invariant_id == "state.pruned_papers_excluded_from_context":
        model.pruned_papers = model.model_context_papers = {"paper-1"}
    elif invariant_id == "state.runtime_roots_are_active_roots":
        model.runtime_root_violations = 1
    elif invariant_id == "events.frontend_events_include_scope_phase":
        model.events.append(WorkflowEvent("proof_progress", {}))
    elif invariant_id == "events.context_overflow_route_identity":
        model.events.append(WorkflowEvent("context_overflow_error", {}))
    elif invariant_id == "events.context_overflow_persists_across_reload":
        model.events.append(WorkflowEvent("context_overflow_error", {"fatal": True, "workflow_mode": "autonomous", "scope": "checkpoint"}))
    elif invariant_id == "events.context_overflow_terminal_stop_once":
        model.events.append(WorkflowEvent("context_overflow_error", {"fatal": True}))
    elif invariant_id == "events.proof_context_overflow_nonfatal":
        model.events.append(WorkflowEvent("proof_context_overflow", {"scope": "candidate", "candidate_id": "candidate-1", "fatal": True}))
    elif invariant_id == "events.autonomous_mandatory_overflow_checkpoint_preserved":
        model.events.append(WorkflowEvent("context_overflow_error", {"workflow_mode": "autonomous", "scope": "checkpoint", "fatal": True, "siblings_drained": True}))
    elif invariant_id == "events.continuous_manual_overflow_terminal_after_drain":
        model.events.append(WorkflowEvent("context_overflow_error", {"scope": "continuous_manual", "fatal": True, "siblings_drained": False, "terminal_after_drain": True}))
    elif invariant_id == "events.proof_verified_after_registration":
        model.events.append(WorkflowEvent("proof_verified", {"proof_id": "missing-proof"}))
    elif invariant_id == "api.hosted_desktop_only_routes_unavailable":
        model.hosted_route_attempts = {"pdf"}
    elif invariant_id == "cli_control.start_template_only_after_committed_start":
        model.cli_templates_after_rejected_start = 1
    elif invariant_id == "cli_control.start_template_credentials_stripped":
        model.cli_template_credential_leaks = 1
    elif invariant_id == "cli_control.hosted_writes_no_artifacts":
        model.cli_hosted_artifacts_written = 1
    elif invariant_id == "cli_control.control_file_owner_lifecycle":
        model.cli_control_file_foreign_removals = 1
    elif invariant_id == "cli_control.template_replays_into_valid_start":
        model.cli_template_replays_rejected = 1
    elif invariant_id == "prompt.user_prompt_direct_injected":
        model.prompt_user_direct_injected = False
    elif invariant_id == "prompt.proof_source_context_required":
        model.proof_source_context_present = False
    elif invariant_id == "prompt.direct_sources_excluded_from_rag":
        model.direct_sources_excluded_from_rag = False
    elif invariant_id == "prompt.mandatory_source_overflow_fails_visible":
        model.mandatory_source_overflow_visible = False
    elif invariant_id == "proof_pruning.artifacts_and_future_memory_preserved":
        model.pruned_proof_occurrences = {"proof-1"}
        model.proof_artifacts = {"proof-1"}
    elif invariant_id == "proof_pruning.owning_run_context_excludes_pruned":
        model.pruned_proof_occurrences = model.owning_run_context_proofs = {"proof-1"}
    elif invariant_id == "proof_pruning.validator_gates_automatic_mutation":
        model.automatic_prune_mutations = 1
    elif invariant_id == "proof_pruning.semantic_distinct_review_preserves_unique_routes":
        model.pruned_proof_occurrences = model.owning_run_context_proofs = {"proof-1"}
    elif invariant_id == "proof_pruning.no_prune_is_valid":
        model.no_prune_responses = model.no_prune_errors = 1
    elif invariant_id == "proof_pruning.review_non_blocking":
        model.pruning_review_pending = True
    elif invariant_id == "proof_pruning.commit_lifecycle_fenced":
        model.stale_prune_commit_attempts = model.stale_prune_mutations = 1
    elif invariant_id == "proof_pruning.context_overflow_truthful":
        model.pruning_success_from_context_overflow = 1
    elif invariant_id == "proof_loop.continuous_explicit_ownership":
        model.continuous_loop_active = True
        model.continuous_restart_resumable = True
    elif invariant_id == "proof_loop.automatic_round_policy_preserved":
        model.automatic_round_maximum = 5
    elif invariant_id == "proof_pruning.occurrence_scope_isolated":
        model.canonical_occurrences = {"canonical": {"proof-1", "proof-2"}}
        model.pruned_proof_occurrences = {"proof-1", "proof-2"}
    elif invariant_id in {
        "live_activity.provider_retry_each_wait_visible",
    }:
        model.provider_retry_waits = 2
        model.provider_retry_attempts = [1]
    elif invariant_id == "live_activity.all_retry_wait_sources_accounted":
        model.retry_wait_inventory_complete = False
        model.retry_wait_inventory_assured = False
    elif invariant_id == "live_activity.provider_retry_identity_stable":
        model.provider_retry_waits = 2
        model.provider_retry_attempts = [1, 2]
        model.provider_retry_event_ids = {"duplicate"}
        model.provider_retry_correlation_ids = {"correlation-1", "correlation-2"}
    elif invariant_id == "live_activity.provider_retry_secret_safe":
        model.provider_retry_secret_leaks = 1
    elif invariant_id == "live_activity.provider_retry_persists_reload":
        model.provider_retry_waits = 1
        model.provider_retry_attempts = [1]
        model.provider_retry_visible_after_reload = False
    elif invariant_id == "live_activity.provider_error_route_identity":
        model.events.append(
            WorkflowEvent(
                "provider_retry_cooldown",
                {
                    "workflow_mode": "autonomous",
                    "scope": "autonomous",
                    "phase": "idle",
                    "role_id": "aggregator_submitter_2",
                    "provider": "openrouter",
                    "message": "OpenRouter API call will retry after a 2-second cooldown (retry 1).",
                },
            )
        )
    elif invariant_id == "live_activity.provider_error_sources_route_attributed":
        model.provider_error_inventory_complete = False
        model.provider_error_inventory_route_attributed = False
    elif invariant_id in {
        "solution_path.activation_review_fenced",
        "proof_competition.secondary_after_primary_exhaustion",
        "provider.exact_role_and_cooldown_scope",
        "feedback_projection.newest_five_whole",
        "bulk_mutation.atomic_revision_fenced",
        "runtime_root.single_owner_bound_paths",
        "proof_run.identity_generation_fenced",
        "proof_framing.allowed_outputs_gate",
        "sleep.unique_owner_released",
        "supercharge_creativity.routing_separation",
        "proof_novelty.group_atomic_same_run",
        "leanoj.parent_control_generation_fences_children",
        "model_output.contract_failure_not_semantic",
        "model_output.normalizations_visible_and_guarded",
        "proof_novelty.collapsed_hypotheses_stored_not_novel",
    }:
        model.law_observations.add(invariant_id)
        model.law_violations.add(invariant_id)
    else:
        raise AssertionError(f"No negative fixture for {invariant_id}")


def test_first_build_catalog_has_stable_ids_fields_and_model_coverage():
    invariant_ids = [spec.invariant_id for spec in INVARIANT_CATALOG]

    assert len(invariant_ids) == len(set(invariant_ids))
    assert EXPECTED_FIRST_BUILD_FIELDS.issubset(FIRST_BUILD_FIELDS)
    assert set(invariant_ids) == set(SCENARIOS_BY_INVARIANT)
    assert invariant_ids_for_adapter("model") == set(invariant_ids)
    assert set(INVARIANTS_BY_ID) == PLAN2_INVARIANT_IDS

    for spec in INVARIANT_CATALOG:
        assert spec.description
        assert spec.crossed_fields


@pytest.mark.parametrize("spec", INVARIANT_CATALOG, ids=lambda spec: spec.invariant_id)
def test_first_build_catalog_invariants_run_against_model_scenarios(tmp_path, spec):
    model = WorkflowModel(runtime_root=tmp_path / spec.invariant_id.replace(".", "_"))
    if spec.invariant_id.startswith("proof_scope.manual_"):
        model.lean.enabled = True

    run_actions(model, SCENARIOS_BY_INVARIANT[spec.invariant_id])

    assert_invariant(model, spec.invariant_id)


@pytest.mark.parametrize("spec", INVARIANT_CATALOG, ids=lambda spec: spec.invariant_id)
def test_every_catalog_checker_rejects_a_minimal_violation_with_replay(tmp_path, spec):
    model = WorkflowModel(runtime_root=tmp_path / "negative")
    _make_invariant_violation(model, spec.invariant_id)

    with pytest.raises(AssertionError, match="Replay:") as exc_info:
        assert_invariant(model, spec.invariant_id)

    assert "inject_invariant_violation" in str(exc_info.value)
