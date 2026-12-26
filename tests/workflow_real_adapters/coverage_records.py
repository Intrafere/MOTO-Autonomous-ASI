from __future__ import annotations

from dataclasses import replace

from tests.workflow_harness.coverage_metadata import InteractionCoverage
from tests.workflow_harness.source_mappings import BUILD_07_REAL_ADAPTER_COVERAGE


def _node(file_name: str, test_name: str) -> str:
    return f"tests/workflow_real_adapters/{file_name}::{test_name}"


PROOF_ROUTE_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_manual_compiler_proof_only_uses_rigor_settings_and_manual_scope",
        fields=("allowed_outputs", "proof_scope_isolation", "prompt_context"),
        invariants=("proof_scope.manual_not_in_autonomous_current",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=("manual_scope", "rigor_settings"),
    ),
    InteractionCoverage(
        scenario_id="real_autonomous_proofs_only_handoff_returns_to_topic_exploration",
        fields=("allowed_outputs", "proof_runtime_gating", "workflow_filesystem_state"),
        invariants=("outputs.proofs_only_no_paper_phase",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=("proofs_only_handoff", "topic_exploration"),
    ),
    InteractionCoverage(
        scenario_id="real_autonomous_provider_credit_pause_preserves_checkpoint_and_resumes",
        fields=("provider_pause_resume", "workflow_filesystem_state", "proof_runtime_gating"),
        invariants=("provider.pause_preserves_checkpoint",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=("provider_pause", "checkpoint_resume"),
    ),
    InteractionCoverage(
        scenario_id="real_leanoj_master_proof_stop_resume_preserves_isolated_state",
        fields=("workflow_filesystem_state", "proof_scope_isolation", "runtime_exclusivity"),
        invariants=("proof_scope.autonomous_events_not_manual",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=("master_proof_persisted", "session_isolation"),
    ),
)

ROUTE_CONFLICT_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_route_start_conflicts_preserve_single_workflow",
        fields=("runtime_exclusivity", "websocket_api_contracts"),
        invariants=("runtime.single_active_workflow",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_route_conflicts.py",
        evidence=("route_conflict_response", "single_active_workflow"),
    ),
    InteractionCoverage(
        scenario_id="real_route_pending_child_activity_counts_as_active",
        fields=("runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("runtime.single_active_workflow",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_route_conflicts.py",
        evidence=("pending_child_activity", "route_conflict_response"),
    ),
)

HIGH_VALUE_GAP_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_parent_action_fencing_unavailable_without_production_seam",
        fields=("runtime_exclusivity", "workflow_filesystem_state", "websocket_api_contracts"),
        invariants=("runtime.parent_action_fences_child_outputs",),
        adapter="real_coordinator",
        result="blocked",
        test_file="tests/workflow_real_adapters/test_high_value_scenarios.py",
        diagnostics={
            "reason": (
                "Focused tests fence a stale child reply after force-paper and LeanOJ Skip/Force, "
                "but no bounded real-coordinator adapter observes a stale lower-tier output "
                "arriving after a parent takeover across a whole run."
            )
        },
    ),
)

HIGH_VALUE_REAL_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_disabled_proof_runtime_skips_autonomous_checkpoint",
        fields=("proof_runtime_gating", "allowed_outputs", "workflow_filesystem_state"),
        invariants=("proof_runtime.no_lean_when_disabled",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_high_value_scenarios.py",
        evidence=("disabled_runtime", "zero_proof_stage_calls"),
    ),
    InteractionCoverage(
        scenario_id="real_hosted_proof_settings_returns_desktop_unavailable",
        fields=("proof_runtime_gating", "websocket_api_contracts", "allowed_outputs"),
        invariants=("proof_runtime.hosted_proof_settings_unavailable",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_high_value_scenarios.py",
        evidence=("hosted_mode", "http_501"),
    ),
)

BUILD_BC_REAL_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_manual_aggregator_route_lifecycle_output_and_temp_root",
        fields=("workflow_filesystem_state", "runtime_exclusivity", "prompt_context"),
        invariants=("runtime.single_active_workflow",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("route_start_stop", "saved_output", "temp_root_containment"),
    ),
    InteractionCoverage(
        scenario_id="real_manual_aggregator_clear_archives_before_clear",
        fields=("proof_scope_isolation", "workflow_filesystem_state"),
        invariants=("proof_scope.manual_clear_archives_active",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("archive_before_clear", "upload_cleanup"),
    ),
    InteractionCoverage(
        scenario_id="real_actual_route_start_conflict_matrix_no_side_effects",
        fields=("runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("runtime.single_active_workflow", "runtime.child_tasks_count_as_active"),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("sixteen_actual_route_calls", "pending_owner", "no_initialize_side_effects"),
    ),
    InteractionCoverage(
        scenario_id="real_manual_aggregator_durable_hydration_and_clear_blocker",
        fields=("workflow_filesystem_state", "proof_scope_isolation", "prompt_context"),
        invariants=("state.runtime_roots_are_active_roots",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("persisted_result_hydration", "temp_root", "blocked_clear_no_archive"),
    ),
    InteractionCoverage(
        scenario_id="real_manual_compiler_rejects_no_allowed_outputs",
        fields=("allowed_outputs", "runtime_exclusivity"),
        invariants=("outputs.at_least_one_output_enabled",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("http_400", "coordinator_not_started"),
    ),
    InteractionCoverage(
        scenario_id="real_generated_proof_appendix_stripping",
        fields=("prompt_context", "proof_scope_isolation"),
        invariants=("proof_scope.generated_appendices_stripped_from_prompts",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("brainstorm_appendix_stripped", "paper_appendix_stripped"),
    ),
    InteractionCoverage(
        scenario_id="real_manual_compiler_papers_lifecycle_and_clear_archive",
        fields=("allowed_outputs", "workflow_filesystem_state", "proof_scope_isolation"),
        invariants=(
            "proof_scope.manual_clear_archives_active",
            "state.clear_removes_active_preserves_history",
        ),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("papers_only_start_stop", "archive_before_appendix_and_paper_clear", "temp_archive_root"),
    ),
    InteractionCoverage(
        scenario_id="real_manual_compiler_proof_only_background_ownership",
        fields=("allowed_outputs", "runtime_exclusivity", "proof_runtime_gating"),
        invariants=("runtime.child_tasks_count_as_active",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("actual_proof_only_start_route", "live_background_task", "second_start_conflict"),
    ),
    InteractionCoverage(
        scenario_id="real_leanoj_coordinator_skip_force_clear_and_intermediate_edit",
        fields=("runtime_exclusivity", "workflow_filesystem_state", "proof_scope_isolation"),
        invariants=("state.runtime_roots_are_active_roots",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("real_skip_consume", "real_force_consume", "state_preserved_then_cleared", "master_proof_temp_root"),
    ),
    InteractionCoverage(
        scenario_id="real_shared_start_guard_representative_race",
        fields=("runtime_exclusivity", "websocket_api_contracts"),
        invariants=("runtime.single_active_workflow",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        evidence=("concurrent_start_race", "one_winner"),
    ),
    InteractionCoverage(
        scenario_id="real_leanoj_full_final_loop_not_safely_bounded",
        fields=("proof_runtime_gating", "workflow_filesystem_state", "websocket_api_contracts"),
        invariants=("events.proof_verified_after_registration",),
        adapter="real_coordinator",
        result="blocked",
        test_file="tests/workflow_real_adapters/test_build_bc_lifecycles.py",
        diagnostics={
            "reason": (
                "The production final loop combines unbounded model iteration, Lean execution, "
                "semantic review, persistence, and registration without a bounded route-level seam. "
                "Direct registration ordering is covered elsewhere; publishing a full lifecycle pass "
                "would require faking the transition owner rather than observing it."
            )
        },
    ),
)

BUILD_D_REAL_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_manual_aggregator_overflow_identity_persists_across_reload",
        fields=("websocket_api_contracts", "workflow_filesystem_state", "provider_pause_resume"),
        invariants=(
            "events.context_overflow_route_identity",
            "events.context_overflow_persists_across_reload",
        ),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_overflow_lifecycles.py",
        evidence=("configured_effective_route", "event_log_reload", "temp_root"),
    ),
    InteractionCoverage(
        scenario_id="real_autonomous_overflow_terminal_stop_once",
        fields=("websocket_api_contracts", "workflow_filesystem_state", "runtime_exclusivity"),
        invariants=(
            "events.context_overflow_route_identity",
            "events.context_overflow_terminal_stop_once",
        ),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_overflow_lifecycles.py",
        evidence=("configured_effective_route", "single_terminal_stop"),
    ),
    InteractionCoverage(
        scenario_id="real_proof_context_overflow_is_scoped_nonfatal",
        fields=("websocket_api_contracts", "proof_runtime_gating", "provider_pause_resume"),
        invariants=(
            "events.context_overflow_route_identity",
            "events.proof_context_overflow_nonfatal",
        ),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_overflow_lifecycles.py",
        evidence=("configured_effective_route", "fatal_false", "no_parent_stop"),
    ),
    InteractionCoverage(
        scenario_id="real_proof_scope_matrix_isolated_under_temp_root",
        fields=("proof_scope_isolation", "workflow_filesystem_state", "websocket_api_contracts"),
        invariants=("proof_scope.manual_not_in_autonomous_current",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_proof_scope_filesystem.py",
        evidence=(
            "autonomous_current_and_history",
            "manual_active_and_history",
            "leanoj_current_and_history",
            "pairwise_sentinels",
        ),
    ),
    InteractionCoverage(
        scenario_id="real_manual_archive_and_leanoj_clear_preserve_scope_contract",
        fields=("proof_scope_isolation", "workflow_filesystem_state", "assistant_memory"),
        invariants=(
            "proof_scope.manual_clear_archives_active",
            "state.clear_removes_active_preserves_history",
        ),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_proof_scope_filesystem.py",
        evidence=("physical_manual_archive", "active_store_empty", "leanoj_root_removed"),
    ),
    InteractionCoverage(
        scenario_id="real_pruned_paper_preserved_but_removed_from_active_context",
        fields=("workflow_filesystem_state", "prompt_context"),
        invariants=("state.pruned_papers_excluded_from_context",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_d_proof_scope_filesystem.py",
        evidence=(
            "pruned_history_downloadable",
            "active_enumeration_empty",
            "brainstorm_reference_removed",
            "rag_source_removed",
            "temp_root",
        ),
    ),
)

BUILD_E_REAL_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_direct_source_rag_exclusion_matrix",
        fields=("prompt_context", "workflow_filesystem_state"),
        invariants=("prompt.direct_sources_excluded_from_rag",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_e_rag_prompt_context.py",
        evidence=(
            "aggregator_direct_and_offloaded_sources",
            "compiler_construction_exclusions",
            "compiler_rigor_exclusions",
            "offloaded_source_retrievable",
        ),
    ),
    InteractionCoverage(
        scenario_id="real_model_visible_prompts_strip_generated_proof_appendices",
        fields=("prompt_context", "proof_scope_isolation", "proof_runtime_gating"),
        invariants=(
            "prompt.generated_appendices_stripped",
            "proof_scope.generated_appendices_stripped_from_prompts",
        ),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_e_prompt_boundaries.py",
        evidence=(
            "paper_head_and_tail_preserved",
            "generated_appendix_absent",
            "verified_library_context_present",
            "rigor_message_captured",
        ),
    ),
    InteractionCoverage(
        scenario_id="real_rigor_mandatory_source_overflow_fails_before_model_or_rag",
        fields=("prompt_context", "proof_runtime_gating", "websocket_api_contracts"),
        invariants=("prompt.mandatory_source_overflow_fails_visible",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_e_prompt_boundaries.py",
        evidence=("visible_value_error", "zero_model_calls", "zero_rag_calls", "source_unchanged"),
    ),
)

CLI_TEST_FILE = "tests/workflow_real_adapters/test_cli_control_routes.py"
CLI_ROUTE_FAKES = (
    "aggregator coordinator, solution-path registry, providers, embeddings, and RAG seams",
)
CLI_CONTROL_REAL_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_start_template_replays_through_cli_into_next_start",
        fields=("cli_control_surface", "runtime_exclusivity", "workflow_filesystem_state", "websocket_api_contracts"),
        invariants=(
            "cli_control.start_template_only_after_committed_start",
            "cli_control.start_template_credentials_stripped",
            "cli_control.template_replays_into_valid_start",
        ),
        adapter="real_route",
        result="passed",
        test_file=CLI_TEST_FILE,
        evidence=("committed_start_saves_template", "credential_free_template", "cli_replay_accepted_by_route"),
        runner="pytest",
        test_selectors=(
            _node("test_cli_control_routes.py", "test_real_start_template_replays_through_cli_into_the_next_real_start"),
        ),
        asserted_invariants=(
            "cli_control.start_template_only_after_committed_start",
            "cli_control.start_template_credentials_stripped",
            "cli_control.template_replays_into_valid_start",
        ),
        real_components=("backend/api/routes/aggregator.py", "backend/shared/cli_control.py", "moto_cli.py"),
        faked_dependencies=CLI_ROUTE_FAKES,
        observed_transition=(
            "real Aggregator start saves a template; the CLI builds the next request from it; "
            "the real route accepts that request and saves the new prompt"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_conflicting_start_saves_no_cli_template",
        fields=("cli_control_surface", "runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("cli_control.start_template_only_after_committed_start",),
        adapter="real_route",
        result="passed",
        test_file=CLI_TEST_FILE,
        evidence=("http_400_conflict", "no_template_written"),
        runner="pytest",
        test_selectors=(_node("test_cli_control_routes.py", "test_real_conflicting_start_saves_no_template"),),
        asserted_invariants=("cli_control.start_template_only_after_committed_start",),
        real_components=("backend/api/routes/aggregator.py", "backend/shared/cli_control.py"),
        faked_dependencies=CLI_ROUTE_FAKES,
        observed_transition="real Aggregator start rejected by an active Compiler leaves no CLI start template",
    ),
    InteractionCoverage(
        scenario_id="real_hosted_start_writes_no_cli_artifacts",
        fields=("cli_control_surface", "websocket_api_contracts", "workflow_filesystem_state"),
        invariants=("cli_control.hosted_writes_no_artifacts",),
        adapter="real_route",
        result="passed",
        test_file=CLI_TEST_FILE,
        evidence=("hosted_mode", "no_template", "no_control_file"),
        runner="pytest",
        test_selectors=(_node("test_cli_control_routes.py", "test_real_hosted_start_writes_no_cli_artifacts"),),
        asserted_invariants=("cli_control.hosted_writes_no_artifacts",),
        real_components=("backend/api/routes/aggregator.py", "backend/shared/cli_control.py"),
        faked_dependencies=CLI_ROUTE_FAKES,
        observed_transition="a committed hosted Aggregator start and control-file publish write no CLI artifacts",
    ),
    InteractionCoverage(
        scenario_id="focused_cli_control_file_ready_and_owner_removed",
        fields=("cli_control_surface", "runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("cli_control.control_file_owner_lifecycle",),
        adapter="focused_production",
        result="passed",
        test_file=CLI_TEST_FILE,
        evidence=("published_after_ready", "cli_discovery_reads_file", "foreign_file_kept", "owner_removed"),
        runner="pytest",
        test_selectors=(
            _node("test_cli_control_routes.py", "test_control_file_published_when_ready_and_removed_only_by_owner"),
        ),
        asserted_invariants=("cli_control.control_file_owner_lifecycle",),
        real_components=("backend/api/main.py", "backend/shared/cli_control.py", "moto_cli.py"),
        faked_dependencies=("backend process lifetime (driven directly instead of through uvicorn)",),
        observed_transition=(
            "the lifespan publishes the control file after ready work; CLI discovery reads it; "
            "cleanup keeps another process's file and removes its own"
        ),
    ),
)

# Existing unit, integration, regression and real-adapter tests that already assert a law
# which previously had model-only evidence. Each test was read before it was linked.
LINKED_EXISTING_TEST_COVERAGE = (
    InteractionCoverage(
        scenario_id="focused_parent_action_fences_stale_child_output",
        fields=(
            "runtime_exclusivity",
            "workflow_filesystem_state",
            "websocket_api_contracts",
        ),
        invariants=("runtime.parent_action_fences_child_outputs",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_force_paper_handoff.py",
        evidence=(
            "test_force_claims_ownership_before_stop_and_proofs_wait_for_drain",
            "test_real_monitor_honors_force_without_restarting_child",
            "test_skip_generation_fences_inflight_brainstorm_submitter",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_force_paper_handoff.py::test_force_claims_ownership_before_stop_and_proofs_wait_for_drain",
            "tests/unit/test_force_paper_handoff.py::test_real_monitor_honors_force_without_restarting_child",
            "tests/integration/test_leanoj_coordinator.py::LeanOJCoordinatorTests::test_skip_generation_fences_inflight_brainstorm_submitter",
        ),
        asserted_invariants=("runtime.parent_action_fences_child_outputs",),
        real_components=(
            "backend/autonomous/core/autonomous_coordinator.py",
            "backend/leanoj/core/leanoj_coordinator.py",
        ),
        faked_dependencies=("child aggregator and model calls",),
        observed_transition=(
            "force paper writing claims ownership and drains the child before the proof handoff; "
            "a LeanOJ submitter reply that returns after Skip is not enqueued"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_disabled_smt_makes_no_translation_call",
        fields=("proof_runtime_gating", "allowed_outputs", "prompt_context"),
        invariants=("proof_runtime.no_smt_when_disabled",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_smt_hint_invariance.py",
        evidence=("test_disabled_smt_makes_no_translation_or_solver_call",),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_smt_hint_invariance.py::test_disabled_smt_makes_no_translation_or_solver_call",
        ),
        asserted_invariants=("proof_runtime.no_smt_when_disabled",),
        real_components=("backend/autonomous/core/proof_verification_stage.py",),
        faked_dependencies=("identification agent",),
        observed_transition="the SMT check returns no hint and never asks for a translation while SMT is disabled",
    ),
    InteractionCoverage(
        scenario_id="focused_output_truncation_is_failed_proof_attempt",
        fields=("proof_runtime_gating", "provider_pause_resume", "prompt_context"),
        invariants=("proof_runtime.truncation_is_attempt_failure",),
        adapter="focused_production",
        result="passed",
        test_file="tests/regressions/test_proof_context_regressions.py",
        evidence=(
            "test_codex_max_output_incomplete_counts_as_failed_attempt",
            "test_codex_output_truncation_bypasses_fallback_and_unrecoverable_notification",
        ),
        runner="pytest",
        test_selectors=(
            "tests/regressions/test_proof_context_regressions.py::ProofContextRegressionTests::test_codex_max_output_incomplete_counts_as_failed_attempt",
            "tests/integration/test_oauth_provider_cooldown.py::APIClientManagerOAuthCooldownTests::test_codex_output_truncation_bypasses_fallback_and_unrecoverable_notification",
        ),
        asserted_invariants=("proof_runtime.truncation_is_attempt_failure",),
        real_components=(
            "backend/autonomous/core/proof_verification_stage.py",
            "backend/autonomous/agents/proof_formalization_agent.py",
            "backend/shared/api_client_manager.py",
        ),
        faked_dependencies=("external providers and proof toolchains",),
        observed_transition=(
            "max-output truncation is reported as five failed proof attempts with no error "
            "checkpoint, no fallback move and no unrecoverable-provider notification"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_autonomous_provider_pause_stop_restart_preserves_checkpoint",
        fields=("provider_pause_resume", "workflow_filesystem_state", "runtime_exclusivity"),
        invariants=("provider.stop_resume_preserves_pause",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=(
            "test_autonomous_provider_pause_stop_reset_restart_uses_real_event_and_metadata",
        ),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_proof_routes.py::test_autonomous_provider_pause_stop_reset_restart_uses_real_event_and_metadata",
        ),
        asserted_invariants=("provider.stop_resume_preserves_pause",),
        real_components=(
            "backend/autonomous/core/autonomous_coordinator.py",
            "backend/autonomous/memory/research_metadata.py",
            "backend/shared/provider_pause.py",
        ),
        faked_dependencies=("proof verification stage",),
        observed_transition=(
            "Stop during an active provider pause keeps the saved proof checkpoint, and a "
            "restarted coordinator resumes the same candidate, attempts and trigger from it"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_leanoj_provider_reset_wakes_paused_work_in_saved_phase",
        fields=("provider_pause_resume", "workflow_filesystem_state", "proof_runtime_gating"),
        invariants=("provider.reset_wakes_without_corrupting_checkpoint",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_proof_routes.py",
        evidence=("test_leanoj_persisted_provider_pause_resumes_before_nonfinal_workflow",),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_proof_routes.py::test_leanoj_persisted_provider_pause_resumes_before_nonfinal_workflow",
        ),
        asserted_invariants=("provider.reset_wakes_without_corrupting_checkpoint",),
        real_components=(
            "backend/leanoj/core/leanoj_coordinator.py",
            "backend/shared/provider_pause.py",
        ),
        faked_dependencies=("LeanOJ workflow body",),
        observed_transition=(
            "a restored provider-paused LeanOJ run waits, a provider reset wakes it, and it "
            "continues in its saved phase with the pause cleared"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_validators_never_receive_assistant_memory",
        fields=("assistant_memory", "prompt_context", "proof_scope_isolation"),
        invariants=(
            "assistant.no_validator_injection",
            "prompt.validator_excludes_assistant_memory",
        ),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_assistant_memory_injection.py",
        evidence=(
            "test_validator_and_critique_calls_do_not_schedule_or_receive_memory",
            "test_prewarm_keeps_validator_excluded",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_assistant_memory_injection.py::AssistantMemoryInjectionTests::test_validator_and_critique_calls_do_not_schedule_or_receive_memory",
            "tests/unit/test_assistant_memory_injection.py::AssistantMemoryInjectionTests::test_prewarm_keeps_validator_excluded",
        ),
        asserted_invariants=(
            "assistant.no_validator_injection",
            "prompt.validator_excludes_assistant_memory",
        ),
        real_components=("backend/shared/api_client_manager.py",),
        faked_dependencies=("Assistant coordinator",),
        observed_transition=(
            "validator and critique calls keep their messages unchanged and schedule no Assistant "
            "retrieval, including through prewarm"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_disabling_session_history_clears_assistant_packs",
        fields=("assistant_memory", "prompt_context", "proof_scope_isolation"),
        invariants=("assistant.disable_clears_live_pack",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_connectivity_status.py",
        evidence=("test_disabling_session_history_clears_live_and_durable_assistant_state",),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_connectivity_status.py::test_disabling_session_history_clears_live_and_durable_assistant_state",
        ),
        asserted_invariants=("assistant.disable_clears_live_pack",),
        real_components=("backend/api/routes/connectivity.py",),
        faked_dependencies=("Assistant coordinator stop and cooldown clearing",),
        observed_transition=(
            "turning Session History Memory off asks the Assistant coordinator to stop with packs "
            "cleared and clears durable cooldown state"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_assistant_retrieval_never_blocks_receiver",
        fields=("assistant_memory", "prompt_context", "provider_pause_resume"),
        invariants=("assistant.non_blocking_retrieval",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_assistant_memory_injection.py",
        evidence=(
            "test_creative_producer_gets_latest_compatible_memory_without_blocking",
            "test_try_to_prove_does_not_wait_for_assistant_refresh",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_assistant_memory_injection.py::AssistantMemoryInjectionTests::test_creative_producer_gets_latest_compatible_memory_without_blocking",
            "tests/integration/test_manual_proof_assistant_prewarm.py::ManualProofAssistantPrewarmTests::test_try_to_prove_does_not_wait_for_assistant_refresh",
        ),
        asserted_invariants=("assistant.non_blocking_retrieval",),
        real_components=("backend/shared/api_client_manager.py", "backend/api/routes/proofs.py"),
        faked_dependencies=("Assistant coordinator", "proof verification stage"),
        observed_transition=(
            "a receiver uses the latest compatible pack while a refresh is only scheduled, and a "
            "manual proof check starts its stage without awaiting Assistant"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_stagnant_pack_backs_off_without_shutdown",
        fields=("assistant_memory", "provider_pause_resume"),
        invariants=("assistant.stagnant_pack_backoff_not_shutdown",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_assistant_proof_memory_cooldown.py",
        evidence=("test_stagnant_cooldown_reaches_max_stage_without_shutdown",),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_assistant_proof_memory_cooldown.py::AssistantCooldownStateMachineTests::test_stagnant_cooldown_reaches_max_stage_without_shutdown",
        ),
        asserted_invariants=("assistant.stagnant_pack_backoff_not_shutdown",),
        real_components=("backend/shared/proof_search/assistant_coordinator.py",),
        faked_dependencies=("Assistant selection results",),
        observed_transition=(
            "repeated same-pack retrieval climbs to the last backoff stage and never sets the "
            "zero-useful shutdown"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_resume_does_not_replay_finished_paper_handoff",
        fields=("workflow_filesystem_state", "allowed_outputs", "provider_pause_resume"),
        invariants=("state.completed_brainstorm_no_replay_handoff",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_autonomous_resume_in_progress_paper.py",
        evidence=(
            "test_paper_already_generated_by_topic_is_dropped",
            "test_pause_during_continuation_decision_does_not_write_another_paper",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_autonomous_resume_in_progress_paper.py::Tier2ResumeTests::test_paper_already_generated_by_topic_is_dropped",
            "tests/unit/test_autonomous_provider_pause_resume.py::ProviderPauseResumeTests::test_pause_during_continuation_decision_does_not_write_another_paper",
        ),
        asserted_invariants=("state.completed_brainstorm_no_replay_handoff",),
        real_components=("backend/autonomous/core/autonomous_coordinator.py",),
        faked_dependencies=("brainstorm, paper and metadata stores", "phase workers"),
        observed_transition=(
            "a resumed run does not compile a paper its topic already generated, and a pause "
            "after a counted paper asks the continuation decision again instead of writing the "
            "paper twice"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_autonomous_mandatory_overflow_stops_durably",
        fields=(
            "websocket_api_contracts",
            "proof_runtime_gating",
            "workflow_filesystem_state",
        ),
        invariants=("events.autonomous_mandatory_overflow_checkpoint_preserved",),
        adapter="focused_production",
        result="passed",
        test_file="tests/regressions/test_proof_context_overflow_metadata.py",
        evidence=(
            "test_round_is_blocked_only_when_no_candidate_reached_the_model",
            "test_autonomous_overflow_lets_running_sibling_finish",
            "test_autonomous_context_overflow_marks_durable_terminal_stop",
            "test_unchanged_validator_route_keeps_candidate_list_overflow_stopped",
        ),
        runner="pytest",
        test_selectors=(
            "tests/regressions/test_proof_context_overflow_metadata.py::test_round_is_blocked_only_when_no_candidate_reached_the_model",
            "tests/regressions/test_proof_context_overflow_metadata.py::test_autonomous_overflow_lets_running_sibling_finish",
            "tests/unit/test_autonomous_proof_rounds.py::AutonomousProofRoundTests::test_autonomous_context_overflow_marks_durable_terminal_stop",
            "tests/unit/test_autonomous_proof_rounds.py::AutonomousProofRoundTests::test_unchanged_validator_route_keeps_candidate_list_overflow_stopped",
        ),
        asserted_invariants=("events.autonomous_mandatory_overflow_checkpoint_preserved",),
        real_components=(
            "backend/autonomous/core/proof_verification_stage.py",
            "backend/autonomous/core/autonomous_coordinator.py",
        ),
        faked_dependencies=("candidate Lean pipeline", "proof stage for the coordinator tests"),
        observed_transition=(
            "a running sibling finishes before the round settles; a round nothing can reach saves "
            "a fatal overflow checkpoint, stops Autonomous with a context-overflow terminal "
            "event, and stays stopped while the route is unchanged"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_proof_source_context_full_or_visible_overflow",
        fields=("prompt_context", "proof_runtime_gating"),
        invariants=("prompt.proof_source_context_required",),
        adapter="focused_production",
        result="passed",
        test_file="tests/regressions/test_output_sabotage_regressions.py",
        evidence=(
            "test_rigor_proof_source_preserves_full_source_context",
            "test_full_source_context_overflow_is_retryable_stage_error",
        ),
        runner="pytest",
        test_selectors=(
            "tests/regressions/test_output_sabotage_regressions.py::test_rigor_proof_source_preserves_full_source_context",
            "tests/regressions/test_proof_context_regressions.py::ProofContextRegressionTests::test_full_source_context_overflow_is_retryable_stage_error",
        ),
        asserted_invariants=("prompt.proof_source_context_required",),
        real_components=(
            "backend/compiler/agents/high_param_submitter.py",
            "backend/autonomous/core/proof_verification_stage.py",
        ),
        faked_dependencies=("external providers and proof toolchains",),
        observed_transition=(
            "proof source context is passed whole, and a source too large to fit produces a "
            "visible proof overflow instead of a truncated or failed attempt"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_solution_path_activation_and_generation_fence",
        fields=("solution_path", "workflow_filesystem_state", "runtime_exclusivity"),
        invariants=("solution_path.activation_review_fenced",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_solution_path_engine.py",
        evidence=(
            "test_reviews_from_run_start_and_persists_one_plan",
            "test_stale_revision_is_re_reviewed",
            "test_stale_detached_proposal_cannot_resurrect_cleared_state",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_solution_path_engine.py::test_reviews_from_run_start_and_persists_one_plan",
            "tests/unit/test_solution_path_engine.py::test_stale_revision_is_re_reviewed",
            "tests/unit/test_solution_path_engine.py::test_stale_detached_proposal_cannot_resurrect_cleared_state",
        ),
        asserted_invariants=("solution_path.activation_review_fenced",),
        real_components=("backend/shared/solution_path/engine.py",),
        faked_dependencies=("reviewer",),
        observed_transition=(
            "a proposal is reviewed from run start and only its approval creates the plan; a proposal reviewed against a "
            "stale revision is reviewed again; a proposal from a cleared generation is refused"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_secondary_formalizer_only_after_primary_exhaustion",
        fields=("proof_competition", "proof_runtime_gating", "provider_pause_resume"),
        invariants=("proof_competition.secondary_after_primary_exhaustion",),
        adapter="focused_production",
        result="passed",
        test_file="tests/test_proof_competition_execution.py",
        evidence=(
            "test_order_isolation_and_cached_success",
            "test_compiler_fallback_is_five_full_attempts_and_isolated",
        ),
        runner="pytest",
        test_selectors=(
            "tests/test_proof_competition_execution.py::test_order_isolation_and_cached_success",
            "tests/unit/test_proof_competition_wiring.py::test_compiler_fallback_is_five_full_attempts_and_isolated",
        ),
        asserted_invariants=("proof_competition.secondary_after_primary_exhaustion",),
        real_components=(
            "backend/autonomous/core/proof_competition.py",
            "backend/compiler/agents/high_param_submitter.py",
        ),
        faked_dependencies=("formalization agents",),
        observed_transition=(
            "the secondary runs only after the primary is exhausted, never after a primary "
            "success or when competition is off, and a recorded success is not run again"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_exact_role_and_provider_cooldown_scope",
        fields=("provider_routing", "provider_pause_resume", "runtime_exclusivity"),
        invariants=("provider.exact_role_and_cooldown_scope",),
        adapter="focused_production",
        result="passed",
        test_file="tests/regressions/test_provider_routing_errors.py",
        evidence=(
            "test_unconfigured_public_role_fails_before_routing_in_both_modes",
            "test_mark_and_read_provider_cooldown",
            "test_daily_free_limit_enters_provider_cooldown_without_rotation",
        ),
        runner="pytest",
        test_selectors=(
            "tests/regressions/test_provider_routing_errors.py::APIClientManagerRouteContextTests::test_unconfigured_public_role_fails_before_routing_in_both_modes",
            "tests/integration/test_oauth_provider_cooldown.py::APIClientManagerOAuthCooldownTests::test_mark_and_read_provider_cooldown",
            "tests/integration/test_openrouter_rate_limit_classification.py::OpenRouterRateLimitClassificationTests::test_daily_free_limit_enters_provider_cooldown_without_rotation",
        ),
        asserted_invariants=("provider.exact_role_and_cooldown_scope",),
        real_components=(
            "backend/shared/api_client_manager.py",
            "backend/shared/openrouter_client.py",
        ),
        faked_dependencies=("provider HTTP transport",),
        observed_transition=(
            "an unconfigured role fails as role_not_configured before Assistant, Boost, "
            "Supercharge or routing; a usage limit cools down its provider; the daily free-model "
            "limit blocks later free-tier calls without sending requests or rotating"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_feedback_projection_newest_whole_entries",
        fields=("feedback_projection", "prompt_context", "provider_pause_resume"),
        invariants=("feedback_projection.newest_five_whole",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_prompt_feedback_budget.py",
        evidence=(
            "test_keeps_largest_newest_whole_entry_suffix",
            "test_newest_entry_is_retained_when_it_cannot_fit",
            "test_long_rejection_streak_keeps_newest_five_feedback_entries",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_prompt_feedback_budget.py::test_keeps_largest_newest_whole_entry_suffix",
            "tests/unit/test_prompt_feedback_budget.py::test_newest_entry_is_retained_when_it_cannot_fit",
            "tests/unit/test_prompt_feedback_budget.py::test_long_rejection_streak_keeps_newest_five_feedback_entries",
        ),
        asserted_invariants=("feedback_projection.newest_five_whole",),
        real_components=(
            "backend/shared/prompt_feedback_budget.py",
            "backend/aggregator/agents/submitter.py",
            "backend/aggregator/memory/local_training.py",
        ),
        faked_dependencies=("token counter",),
        observed_transition=(
            "fitting keeps the largest newest suffix of whole entries, never drops the newest "
            "entry, and a twenty-rejection streak leaves the newest five"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_bulk_mutation_all_or_none",
        fields=("bulk_mutation", "workflow_filesystem_state", "proof_scope_isolation"),
        invariants=("bulk_mutation.atomic_revision_fenced",),
        adapter="focused_production",
        result="passed",
        test_file="tests/integration/test_proof_routes.py",
        evidence=(
            "test_bulk_live_context_validation_failure_changes_nothing",
            "test_bulk_live_context_rolls_back_all_records_on_index_failure",
            "test_paper_batch_rolls_back_selected_files_without_erasing_unrelated_write",
        ),
        runner="pytest",
        test_selectors=(
            "tests/integration/test_proof_routes.py::ProofBuild01PersistenceTests::test_bulk_live_context_validation_failure_changes_nothing",
            "tests/integration/test_proof_routes.py::ProofBuild01PersistenceTests::test_bulk_live_context_rolls_back_all_records_on_index_failure",
            "tests/integration/test_paper_bulk_prune_contract.py::test_paper_batch_rolls_back_selected_files_without_erasing_unrelated_write",
        ),
        asserted_invariants=("bulk_mutation.atomic_revision_fenced",),
        real_components=(
            "backend/autonomous/memory/proof_database.py",
            "backend/api/routes/autonomous.py",
        ),
        faked_dependencies=("forced index and file failures",),
        observed_transition=(
            "a bulk proof change with one stale occurrence or a failed index write leaves every "
            "record and the revision unchanged; a failed paper batch restores its own files and "
            "keeps an unrelated concurrent write"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_runtime_root_single_owner_and_rebind",
        fields=("runtime_root_ownership", "runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("runtime_root.single_owner_bound_paths",),
        adapter="focused_production",
        result="passed",
        test_file="tests/test_runtime_root_lock.py",
        evidence=(
            "test_runtime_root_lease_rejects_same_process_owner",
            "test_bind_runtime_roots_rederives_complete_mutable_graph",
        ),
        runner="pytest",
        test_selectors=(
            "tests/test_runtime_root_lock.py::test_runtime_root_lease_rejects_same_process_owner",
            "tests/test_runtime_root_isolation.py::test_bind_runtime_roots_rederives_complete_mutable_graph",
        ),
        asserted_invariants=("runtime_root.single_owner_bound_paths",),
        real_components=("backend/shared/runtime_root_lock.py", "backend/shared/config.py"),
        faked_dependencies=("temporary data roots",),
        observed_transition=(
            "a second lease on an owned root is refused until release, and binding a new root "
            "re-derives every mutable path under it"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_proof_run_stop_route_rejects_stale_generation",
        fields=("proof_run_identity", "websocket_api_contracts", "workflow_filesystem_state"),
        invariants=("proof_run.identity_generation_fenced",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_build_07_proof_loop_lifecycle.py",
        evidence=("test_real_continuous_stop_route_is_generation_fenced_and_cleans_up",),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_build_07_proof_loop_lifecycle.py::test_real_continuous_stop_route_is_generation_fenced_and_cleans_up",
        ),
        asserted_invariants=("proof_run.identity_generation_fenced",),
        real_components=(
            "backend/api/routes/proofs.py",
            "backend/autonomous/core/proof_run_manager.py",
        ),
        faked_dependencies=("proof verification stage", "sleep inhibitor"),
        observed_transition=(
            "the Stop route answers 409 for a stale lifecycle generation and stops the run once "
            "for the current one"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_proof_run_updates_generation_fenced",
        fields=("proof_run_identity", "websocket_api_contracts", "workflow_filesystem_state"),
        invariants=("proof_run.identity_generation_fenced",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_proof_run_manager.py",
        evidence=(
            "test_stop_wakes_wait_and_blocks_stale_nonterminal_update",
            "test_continuous_lifecycle_events_are_typed_and_generation_scoped",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_proof_run_manager.py::ProofRunManagerTests::test_stop_wakes_wait_and_blocks_stale_nonterminal_update",
            "tests/unit/test_proof_run_manager.py::ProofRunManagerTests::test_continuous_lifecycle_events_are_typed_and_generation_scoped",
        ),
        asserted_invariants=("proof_run.identity_generation_fenced",),
        real_components=("backend/autonomous/core/proof_run_manager.py",),
        faked_dependencies=("event callbacks",),
        observed_transition=(
            "a late status update cannot undo Stop, and every lifecycle event carries the run id, "
            "source and lifecycle generation"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_proof_framing_gate_follows_allowed_outputs",
        fields=("proof_framing", "allowed_outputs", "proof_runtime_gating"),
        invariants=("proof_framing.allowed_outputs_gate",),
        adapter="focused_production",
        result="passed",
        test_file="tests/integration/test_allowed_outputs.py",
        evidence=(
            "test_proof_framing_gate_is_not_called_when_proof_output_is_disabled",
            "test_disabled_proof_output_blocks_persisted_framing_injection",
            "test_fresh_start_awaits_proof_framing_gate_once_before_research",
        ),
        runner="pytest",
        test_selectors=(
            "tests/integration/test_allowed_outputs.py::AutonomousProofFramingAllowedOutputTests::test_proof_framing_gate_is_not_called_when_proof_output_is_disabled",
            "tests/integration/test_allowed_outputs.py::AutonomousProofFramingAllowedOutputTests::test_disabled_proof_output_blocks_persisted_framing_injection",
            "tests/unit/test_autonomous_proof_rounds.py::AutonomousProofFramingBoundaryTests::test_fresh_start_awaits_proof_framing_gate_once_before_research",
        ),
        asserted_invariants=("proof_framing.allowed_outputs_gate",),
        real_components=("backend/autonomous/core/autonomous_coordinator.py",),
        faked_dependencies=("model call", "research phases"),
        observed_transition=(
            "a fresh start awaits the framing gate once before research; with proofs disabled the "
            "gate makes no model call and stale framing is neither kept nor injected"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_sleep_owners_unique_and_released",
        fields=("sleep_ownership", "runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("sleep.unique_owner_released",),
        adapter="focused_production",
        result="passed",
        test_file="tests/test_sleep_inhibitor.py",
        evidence=(
            "test_windows_inhibitor_is_owner_idempotent_and_releases_after_last_owner",
            "test_workflow_guard_commits_and_releases_one_owner",
            "test_manual_proof_check_owns_sleep_until_terminal_cleanup",
        ),
        runner="pytest",
        test_selectors=(
            "tests/test_sleep_inhibitor.py::test_windows_inhibitor_is_owner_idempotent_and_releases_after_last_owner",
            "tests/test_workflow_start_guard_ownership.py::test_workflow_guard_commits_and_releases_one_owner",
            "tests/integration/test_manual_proof_assistant_prewarm.py::ManualProofAssistantPrewarmTests::test_manual_proof_check_owns_sleep_until_terminal_cleanup",
        ),
        asserted_invariants=("sleep.unique_owner_released",),
        real_components=(
            "backend/shared/sleep_inhibitor.py",
            "backend/shared/workflow_start_guard.py",
            "backend/api/routes/proofs.py",
        ),
        faked_dependencies=("Windows power API", "proof verification stage"),
        observed_transition=(
            "a repeated owner is counted once and the native request closes after the last owner; "
            "a workflow lease and a manual proof check each acquire one owner and release it at "
            "terminal cleanup"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_supercharge_wraps_and_creativity_steers_prompts",
        fields=("answer_wrappers", "prompt_context", "provider_pause_resume"),
        invariants=("supercharge_creativity.routing_separation",),
        adapter="focused_production",
        result="passed",
        test_file="tests/unit/test_supercharge_sequential.py",
        evidence=(
            "test_steps_run_in_order_until_depth_answers_are_accepted",
            "test_aggregator_prompt_adds_creativity_block_only_when_enabled",
            "test_aggregator_submitter_uses_every_fifth_valid_submission_slot",
        ),
        runner="pytest",
        test_selectors=(
            "tests/unit/test_supercharge_sequential.py::test_steps_run_in_order_until_depth_answers_are_accepted",
            "tests/unit/test_creativity_emphasis_boost.py::CreativityEmphasisBoostTests::test_aggregator_prompt_adds_creativity_block_only_when_enabled",
            "tests/unit/test_creativity_emphasis_boost.py::CreativityEmphasisBoostTests::test_aggregator_submitter_uses_every_fifth_valid_submission_slot",
        ),
        asserted_invariants=("supercharge_creativity.routing_separation",),
        real_components=(
            "backend/shared/api_client_manager.py",
            "backend/aggregator/prompts/submitter_prompts.py",
            "backend/aggregator/agents/submitter.py",
        ),
        faked_dependencies=("provider completions",),
        observed_transition=(
            "a Supercharged role call runs successive answers inside the router, each accepted or "
            "rejected by the workflow Validator until its Acceptance Depth is reached, while "
            "creativity only adds a prompt block on every fifth slot of a submitter"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_group_novelty_atomic_same_run",
        fields=("group_novelty", "proof_scope_isolation", "prompt_context"),
        invariants=("proof_novelty.group_atomic_same_run",),
        adapter="focused_production",
        result="passed",
        test_file="tests/regressions/test_proof_context_regressions.py",
        evidence=(
            "test_group_novelty_injection_is_atomic_and_not_standalone",
            "test_incomplete_group_injection_returns_no_marker_block",
            "test_proof_novelty_group_scope_requires_supplied_verified_ids",
        ),
        runner="pytest",
        test_selectors=(
            "tests/regressions/test_proof_context_regressions.py::ProofContextRegressionTests::test_group_novelty_injection_is_atomic_and_not_standalone",
            "tests/regressions/test_proof_context_regressions.py::ProofContextRegressionTests::test_incomplete_group_injection_returns_no_marker_block",
            "tests/regressions/test_proof_context_regressions.py::ProofContextRegressionTests::test_proof_novelty_group_scope_requires_supplied_verified_ids",
        ),
        asserted_invariants=("proof_novelty.group_atomic_same_run",),
        real_components=(
            "backend/autonomous/memory/proof_database.py",
            "backend/autonomous/core/proof_novelty.py",
        ),
        faked_dependencies=("novelty model reply",),
        observed_transition=(
            "a group rank is injected once with its claim and full member list, an incomplete "
            "group is left out, and a group judgment keeps only supplied verified member ids"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_leanoj_control_generation_fences_children",
        fields=("leanoj_parent_control", "runtime_exclusivity", "workflow_filesystem_state"),
        invariants=("leanoj.parent_control_generation_fences_children",),
        adapter="focused_production",
        result="passed",
        test_file="tests/integration/test_leanoj_coordinator.py",
        evidence=(
            "test_skip_generation_fences_inflight_brainstorm_submitter",
            "test_force_generation_fences_inflight_prune_review",
        ),
        runner="pytest",
        test_selectors=(
            "tests/integration/test_leanoj_coordinator.py::LeanOJCoordinatorTests::test_skip_generation_fences_inflight_brainstorm_submitter",
            "tests/integration/test_leanoj_coordinator.py::LeanOJCoordinatorTests::test_force_generation_fences_inflight_prune_review",
        ),
        asserted_invariants=("leanoj.parent_control_generation_fences_children",),
        real_components=("backend/leanoj/core/leanoj_coordinator.py",),
        faked_dependencies=("model calls",),
        observed_transition=(
            "a submitter reply after Skip is not enqueued, and a prune review that returns after "
            "Force applies no operation"
        ),
    ),
)

# Tests written for laws that no existing test asserted.
NEW_LAW_TEST_COVERAGE = (
    InteractionCoverage(
        scenario_id="real_papers_only_autonomous_run_does_no_proof_work",
        fields=("allowed_outputs", "proof_runtime_gating", "provider_pause_resume"),
        invariants=("outputs.papers_only_skips_proof_work",),
        adapter="real_coordinator",
        result="passed",
        test_file="tests/workflow_real_adapters/test_output_prompt_event_laws.py",
        evidence=("framing_gate_no_model_call", "checkpoints_skip_proof_stage", "brainstorm_handoff"),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_output_prompt_event_laws.py::"
            "test_papers_only_autonomous_run_does_no_proof_model_or_tool_work",
        ),
        asserted_invariants=("outputs.papers_only_skips_proof_work",),
        real_components=("backend/autonomous/core/autonomous_coordinator.py",),
        faked_dependencies=("proof verification stage", "brainstorm and metadata stores"),
        observed_transition=(
            "with Lean and SMT available but proofs disallowed, the framing gate makes no "
            "model call and the brainstorm and paper checkpoints and the completed-brainstorm "
            "handoff finish without starting the proof stage"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_proof_verified_follows_registration",
        fields=("websocket_api_contracts", "proof_scope_isolation"),
        invariants=("events.proof_verified_after_registration",),
        adapter="focused_production",
        result="passed",
        test_file="tests/workflow_real_adapters/test_output_prompt_event_laws.py",
        evidence=("no_event_while_registering", "event_names_registered_proof"),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_output_prompt_event_laws.py::"
            "test_proof_verified_is_emitted_only_after_registration_and_names_the_proof",
        ),
        asserted_invariants=("events.proof_verified_after_registration",),
        real_components=("backend/autonomous/core/proof_verification_stage.py",),
        faked_dependencies=(
            "candidate Lean pipeline",
            "proof registration",
            "candidate-list Validator reply",
        ),
        observed_transition=(
            "after Lean accepts a proof and a first registration fails, no proof_verified is "
            "sent while registration is in flight; one is sent after it and carries the "
            "registered proof id"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_continuous_manual_overflow_ends_run_after_candidates_settle",
        fields=("websocket_api_contracts", "continuous_proof_loop", "runtime_exclusivity"),
        invariants=("events.continuous_manual_overflow_terminal_after_drain",),
        adapter="real_route",
        result="passed",
        test_file="tests/workflow_real_adapters/test_output_prompt_event_laws.py",
        evidence=("candidate_local_overflow_continues", "blocked_round_ends_after_late_candidate"),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_output_prompt_event_laws.py::"
            "test_continuous_manual_run_ends_on_overflow_only_after_every_candidate_settled",
        ),
        asserted_invariants=("events.continuous_manual_overflow_terminal_after_drain",),
        real_components=(
            "backend/api/routes/proofs.py",
            "backend/autonomous/core/proof_run_manager.py",
            "backend/autonomous/core/proof_round_driver.py",
            "backend/autonomous/core/proof_verification_stage.py",
        ),
        faked_dependencies=("candidate Lean pipeline", "candidate-list Validator reply"),
        observed_transition=(
            "a continuous manual run continues past a round where one candidate overflowed "
            "and its sibling reached the model, and ends with one fatal context_overflow_error "
            "only after every candidate of a round nothing could reach has settled"
        ),
    ),
    InteractionCoverage(
        scenario_id="focused_user_prompt_direct_while_database_is_offloaded",
        fields=("prompt_context", "assistant_memory", "proof_runtime_gating"),
        invariants=("prompt.user_prompt_direct_injected",),
        adapter="focused_production",
        result="passed",
        test_file="tests/workflow_real_adapters/test_output_prompt_event_laws.py",
        evidence=("prompt_verbatim_before_retrieved_evidence", "oversized_prompt_stops_call"),
        runner="pytest",
        test_selectors=(
            "tests/workflow_real_adapters/test_output_prompt_event_laws.py::"
            "test_user_prompt_is_direct_injected_whole_even_when_other_context_is_offloaded",
        ),
        asserted_invariants=("prompt.user_prompt_direct_injected",),
        real_components=(
            "backend/aggregator/agents/submitter.py",
            "backend/aggregator/core/context_allocator.py",
        ),
        faked_dependencies=("RAG index", "submitter model reply"),
        observed_transition=(
            "the submitter prompt carries the whole user prompt ahead of retrieved evidence "
            "while the accepted-submission database is offloaded, and a prompt too large to "
            "inject stops the call before any model or retrieval request"
        ),
    ),
    InteractionCoverage(
        scenario_id="real_frontend_event_scope_and_phase_not_universal",
        fields=("websocket_api_contracts", "proof_scope_isolation", "provider_pause_resume"),
        invariants=("events.frontend_events_include_scope_phase",),
        adapter="real_route",
        result="blocked",
        test_file="tests/workflow_real_adapters/test_output_prompt_event_laws.py",
        blocked_dependencies=("run scope and phase on Assistant pack events",),
        diagnostics={
            "reason": (
                "Proof-run, proof-stage and pruning events carry workflow, run, generation, "
                "source and phase at the WebSocket boundary "
                "(test_proof_events_reach_the_websocket_with_owning_scope_and_phase), but "
                "assistant_proof_pack_stopped is broadcast with a workflow only, so the law "
                "does not hold for every event family it names."
            )
        },
    ),
)

_UNLINKED_REAL_ADAPTER_COVERAGE = (
    ROUTE_CONFLICT_COVERAGE
    + PROOF_ROUTE_COVERAGE
    + HIGH_VALUE_REAL_COVERAGE
    + BUILD_BC_REAL_COVERAGE
    + BUILD_D_REAL_COVERAGE
    + BUILD_E_REAL_COVERAGE
    + BUILD_07_REAL_ADAPTER_COVERAGE
    + HIGH_VALUE_GAP_COVERAGE
    + CLI_CONTROL_REAL_COVERAGE
    + LINKED_EXISTING_TEST_COVERAGE
    + NEW_LAW_TEST_COVERAGE
)


_EXPLICIT_EVIDENCE: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "real_manual_compiler_proof_only_uses_rigor_settings_and_manual_scope": (
        (_node("test_proof_routes.py", "test_manual_compiler_proof_only_uses_rigor_settings_and_manual_scope"),),
        ("proof_scope.manual_not_in_autonomous_current",),
    ),
    "real_autonomous_proofs_only_handoff_returns_to_topic_exploration": (
        (_node("test_proof_routes.py", "test_autonomous_proofs_only_brainstorm_handoff_returns_to_topic_exploration"),),
        ("outputs.proofs_only_no_paper_phase",),
    ),
    "real_autonomous_provider_credit_pause_preserves_checkpoint_and_resumes": (
        (_node("test_proof_routes.py", "test_autonomous_provider_credit_pause_preserves_checkpoint_and_resumes"),),
        ("provider.pause_preserves_checkpoint",),
    ),
    "real_leanoj_master_proof_stop_resume_preserves_isolated_state": (
        (_node("test_proof_routes.py", "test_leanoj_master_proof_stop_resume_preserves_isolated_state"),),
        ("proof_scope.autonomous_events_not_manual",),
    ),
    "real_route_start_conflicts_preserve_single_workflow": (
        (_node("test_route_conflicts.py", "test_real_route_start_conflicts_preserve_single_workflow_invariant"),),
        ("runtime.single_active_workflow",),
    ),
    "real_route_pending_child_activity_counts_as_active": (
        (_node("test_route_conflicts.py", "test_real_autonomous_route_counts_pending_child_activity_as_active"),),
        ("runtime.single_active_workflow",),
    ),
    "real_disabled_proof_runtime_skips_autonomous_checkpoint": (
        (_node("test_high_value_scenarios.py", "test_disabled_proof_runtime_skips_autonomous_checkpoint"),),
        ("proof_runtime.no_lean_when_disabled",),
    ),
    "real_hosted_proof_settings_returns_desktop_unavailable": (
        (_node("test_high_value_scenarios.py", "test_hosted_proof_settings_returns_desktop_unavailable"),),
        ("proof_runtime.hosted_proof_settings_unavailable",),
    ),
    "real_manual_aggregator_route_lifecycle_output_and_temp_root": (
        (_node("test_build_bc_lifecycles.py", "test_manual_aggregator_real_route_start_stop_output_and_temp_root"),),
        ("runtime.single_active_workflow",),
    ),
    "real_manual_aggregator_clear_archives_before_clear": (
        (_node("test_build_bc_lifecycles.py", "test_manual_aggregator_clear_archives_before_destructive_clear"),),
        ("proof_scope.manual_clear_archives_active",),
    ),
    "real_actual_route_start_conflict_matrix_no_side_effects": (
        (_node("test_build_bc_lifecycles.py", "test_actual_route_start_conflict_matrix_has_no_start_side_effects"),),
        ("runtime.single_active_workflow", "runtime.child_tasks_count_as_active"),
    ),
    "real_manual_aggregator_durable_hydration_and_clear_blocker": (
        (
            _node("test_build_bc_lifecycles.py", "test_manual_aggregator_durable_results_hydrate_from_temp_root"),
            _node("test_build_bc_lifecycles.py", "test_manual_aggregator_clear_blocker_has_no_destructive_side_effects"),
        ),
        ("state.runtime_roots_are_active_roots",),
    ),
    "real_manual_compiler_rejects_no_allowed_outputs": (
        (_node("test_build_bc_lifecycles.py", "test_manual_compiler_rejects_invalid_output_selection_before_start"),),
        ("outputs.at_least_one_output_enabled",),
    ),
    "real_generated_proof_appendix_stripping": (
        (_node("test_build_bc_lifecycles.py", "test_generated_proof_appendices_are_stripped_without_truncating_body"),),
        ("proof_scope.generated_appendices_stripped_from_prompts",),
    ),
    "real_manual_compiler_papers_lifecycle_and_clear_archive": (
        (
            _node("test_build_bc_lifecycles.py", "test_manual_compiler_real_papers_only_route_start_stop"),
            _node("test_build_bc_lifecycles.py", "test_manual_compiler_clear_archives_before_paper_clear"),
        ),
        ("proof_scope.manual_clear_archives_active", "state.clear_removes_active_preserves_history"),
    ),
    "real_manual_compiler_proof_only_background_ownership": (
        (_node("test_build_bc_lifecycles.py", "test_manual_compiler_proof_only_route_owns_background_task"),),
        ("runtime.child_tasks_count_as_active",),
    ),
    "real_leanoj_coordinator_skip_force_clear_and_intermediate_edit": (
        (
            _node("test_build_bc_lifecycles.py", "test_leanoj_real_coordinator_skip_force_consume_and_route_clear"),
            _node("test_build_bc_lifecycles.py", "test_leanoj_real_intermediate_master_proof_edit_stays_in_temp_root"),
        ),
        ("state.runtime_roots_are_active_roots",),
    ),
    "real_shared_start_guard_representative_race": (
        (_node("test_build_bc_lifecycles.py", "test_actual_compiler_and_aggregator_route_start_race_has_one_winner"),),
        ("runtime.single_active_workflow",),
    ),
    "real_manual_aggregator_overflow_identity_persists_across_reload": (
        (_node("test_build_d_overflow_lifecycles.py", "test_manual_aggregator_fatal_overflow_preserves_route_and_reloads"),),
        ("events.context_overflow_route_identity", "events.context_overflow_persists_across_reload"),
    ),
    "real_autonomous_overflow_terminal_stop_once": (
        (_node("test_build_d_overflow_lifecycles.py", "test_autonomous_fatal_overflow_terminal_stop_emits_exactly_once"),),
        ("events.context_overflow_route_identity", "events.context_overflow_terminal_stop_once"),
    ),
    "real_proof_context_overflow_is_scoped_nonfatal": (
        (_node("test_build_d_overflow_lifecycles.py", "test_nonfatal_proof_overflow_emits_once_without_parent_stop"),),
        ("events.context_overflow_route_identity", "events.proof_context_overflow_nonfatal"),
    ),
    "real_proof_scope_matrix_isolated_under_temp_root": (
        (
            _node("test_build_d_proof_scope_filesystem.py", "test_autonomous_current_and_library_routes_do_not_read_manual_scope"),
            _node("test_build_d_proof_scope_filesystem.py", "test_manual_clear_archive_moves_active_proofs_to_history_only"),
            _node("test_build_d_proof_scope_filesystem.py", "test_leanoj_current_and_history_routes_are_disjoint_then_clear_removes_root"),
        ),
        ("proof_scope.manual_not_in_autonomous_current",),
    ),
    "real_manual_archive_and_leanoj_clear_preserve_scope_contract": (
        (
            _node("test_build_d_proof_scope_filesystem.py", "test_manual_clear_archive_moves_active_proofs_to_history_only"),
            _node("test_build_d_proof_scope_filesystem.py", "test_leanoj_current_and_history_routes_are_disjoint_then_clear_removes_root"),
        ),
        ("proof_scope.manual_clear_archives_active", "state.clear_removes_active_preserves_history"),
    ),
    "real_pruned_paper_preserved_but_removed_from_active_context": (
        (_node("test_build_d_proof_scope_filesystem.py", "test_pruned_paper_moves_to_temp_history_and_route_excludes_active_file"),),
        ("state.pruned_papers_excluded_from_context",),
    ),
    "real_direct_source_rag_exclusion_matrix": (
        tuple(
            _node("test_build_e_rag_prompt_context.py", name)
            for name in (
                "test_build_e_aggregator_mixed_direct_and_offloaded_sources_are_excluded",
                "test_build_e_aggregator_source_becomes_retrievable_when_offloaded",
                "test_build_e_compiler_construction_excludes_direct_sources_and_keeps_references",
                "test_build_e_compiler_rigor_excludes_direct_outline_and_paper",
            )
        ),
        ("prompt.direct_sources_excluded_from_rag",),
    ),
    "real_model_visible_prompts_strip_generated_proof_appendices": (
        (
            _node("test_build_e_prompt_boundaries.py", "test_real_proof_formalization_message_keeps_source_boundaries_and_verified_library"),
            _node("test_build_e_prompt_boundaries.py", "test_real_compiler_rigor_message_strips_theorem_appendix_and_keeps_proof_summary"),
        ),
        ("prompt.generated_appendices_stripped", "proof_scope.generated_appendices_stripped_from_prompts"),
    ),
    "real_rigor_mandatory_source_overflow_fails_before_model_or_rag": (
        (_node("test_build_e_prompt_boundaries.py", "test_real_compiler_rigor_mandatory_full_source_overflow_is_visible_and_pre_llm"),),
        ("prompt.mandatory_source_overflow_fails_visible",),
    ),
}

_PRODUCTION_COMPONENTS_BY_TEST_FILE = {
    "tests/workflow_real_adapters/test_proof_routes.py": (
        "backend/api/routes/compiler.py",
        "backend/autonomous/core/autonomous_coordinator.py",
        "backend/leanoj/core/leanoj_coordinator.py",
    ),
    "tests/workflow_real_adapters/test_route_conflicts.py": (
        "backend/shared/workflow_start_guard.py",
        "backend/api/routes/autonomous.py",
    ),
    "tests/workflow_real_adapters/test_high_value_scenarios.py": (
        "backend/autonomous/core/autonomous_coordinator.py",
        "backend/api/routes/proofs.py",
    ),
    "tests/workflow_real_adapters/test_build_bc_lifecycles.py": (
        "backend/api/routes/aggregator.py",
        "backend/api/routes/compiler.py",
        "backend/api/routes/leanoj.py",
    ),
    "tests/workflow_real_adapters/test_build_d_overflow_lifecycles.py": (
        "backend/aggregator/core/coordinator.py",
        "backend/autonomous/core/autonomous_coordinator.py",
    ),
    "tests/workflow_real_adapters/test_build_d_proof_scope_filesystem.py": (
        "backend/api/routes/proofs.py",
        "backend/autonomous/memory/proof_database.py",
    ),
    "tests/workflow_real_adapters/test_build_e_rag_prompt_context.py": (
        "backend/aggregator/core/context_allocator.py",
        "backend/compiler/core/compiler_rag_manager.py",
    ),
    "tests/workflow_real_adapters/test_build_e_prompt_boundaries.py": (
        "backend/autonomous/agents/proof_formalization_agent.py",
        "backend/compiler/agents/high_param_submitter.py",
    ),
}


def _link_passed_records() -> tuple[InteractionCoverage, ...]:
    linked: list[InteractionCoverage] = []
    for record in _UNLINKED_REAL_ADAPTER_COVERAGE:
        if record.result != "passed":
            linked.append(
                replace(
                    record,
                    blocked_dependencies=record.blocked_dependencies
                    or ("unavailable bounded production transition seam",),
                )
            )
            continue
        if record.test_selectors:
            selectors = record.test_selectors
            asserted_invariants = record.asserted_invariants
            real_components = record.real_components
            faked_dependencies = record.faked_dependencies
            observed_transition = record.observed_transition
        else:
            try:
                selectors, asserted_invariants = _EXPLICIT_EVIDENCE[record.scenario_id]
                real_components = _PRODUCTION_COMPONENTS_BY_TEST_FILE[record.test_file]
            except KeyError as exc:
                raise AssertionError(
                    f"Passed coverage record {record.scenario_id} lacks an explicit evidence declaration"
                ) from exc
            faked_dependencies = ("external providers and proof toolchains",)
            observed_transition = "; ".join(record.evidence)
        linked.append(
            replace(
                record,
                runner=record.runner or "pytest",
                test_selectors=selectors,
                asserted_invariants=asserted_invariants,
                real_components=real_components,
                faked_dependencies=faked_dependencies,
                observed_transition=observed_transition,
            )
        )
    return tuple(linked)


REAL_ADAPTER_COVERAGE = _link_passed_records()
