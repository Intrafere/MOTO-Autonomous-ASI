"""A role's Supercharge Acceptance Depth travels with its Supercharge setting.

A non-default depth set on a start request must reach the ModelConfig each
configured role is routed with, the same way ``supercharge_enabled`` does.
"""
from __future__ import annotations

import unittest
from unittest import mock

from backend.aggregator.core import coordinator as aggregator_module
from backend.api.routes import aggregator as aggregator_route
from backend.compiler.core import compiler_coordinator as compiler_module
from backend.shared.config import rag_config, system_config
from backend.shared.models import (
    AggregatorStartRequest,
    DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH,
    SubmitterConfig,
)
from backend.shared.workflow_start_guard import workflow_start_guard
from backend.shared.role_temperature import without_blank_temperature


def _agent_factory(*_args, **_kwargs):
    agent = mock.MagicMock()
    agent.initialize = mock.AsyncMock()
    agent.task_sequence = 0
    return agent


class AggregatorAcceptanceDepthTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_request_depths_reach_aggregator_role_configs(self) -> None:
        request = AggregatorStartRequest(
            user_prompt="Aggregate.",
            submitter_configs=[
                SubmitterConfig(
                    submitter_id=1,
                    provider="openrouter",
                    model_id="submitter-model",
                    context_window=4096,
                    max_output_tokens=512,
                    supercharge_enabled=True,
                    supercharge_acceptance_depth=7,
                )
            ],
            validator_provider="openrouter",
            validator_model="validator-model",
            validator_context_size=4096,
            validator_max_output_tokens=512,
            validator_supercharge_enabled=True,
            validator_supercharge_acceptance_depth=5,
        )
        coordinator = aggregator_module.Coordinator()
        configured = {}
        saved_rag = {
            key: getattr(rag_config, key)
            for key in (
                "validator_context_window",
                "validator_max_output_tokens",
                "submitter_context_window",
                "submitter_max_output_tokens",
            )
        }

        def capture(role_id, config):
            configured[role_id] = config

        try:
            with (
                mock.patch.object(aggregator_route, "_get_start_conflict", return_value=None),
                mock.patch.object(aggregator_route, "save_manual_aggregator_prompt", new=mock.AsyncMock()),
                mock.patch.object(aggregator_route, "save_manual_main_submitter_config", new=mock.AsyncMock()),
                mock.patch.object(aggregator_route, "require_embedding_provider_ready", new=mock.AsyncMock()),
                mock.patch.object(aggregator_route, "_require_openrouter_host_provider_available", new=mock.AsyncMock()),
                mock.patch.object(aggregator_route.api_client_manager, "configure_role", side_effect=capture),
                mock.patch.object(aggregator_route.coordinator, "initialize", new=mock.AsyncMock()) as initialize,
                mock.patch.object(
                    aggregator_route.coordinator,
                    "start",
                    new=mock.AsyncMock(
                        side_effect=lambda: setattr(aggregator_route.coordinator, "is_running", True)
                    ),
                ),
                mock.patch.object(aggregator_route.token_tracker, "reset"),
                mock.patch.object(aggregator_route.token_tracker, "start_timer"),
            ):
                await aggregator_route.start_aggregator(request)

            self.assertEqual(configured["aggregator_assistant"].supercharge_acceptance_depth, 5)
            self.assertEqual(configured["manual_solution_path_reviewer"].supercharge_acceptance_depth, 7)
            kwargs = initialize.await_args.kwargs

            with (
                mock.patch.object(aggregator_module.api_client_manager, "configure_role", side_effect=capture),
                mock.patch.object(aggregator_module.lm_studio_client, "get_loaded_models", new=mock.AsyncMock(return_value=[])),
                mock.patch.object(aggregator_module.shared_training_memory, "initialize", new=mock.AsyncMock()),
                mock.patch.object(aggregator_module.shared_training_memory, "set_rechunk_callback"),
                mock.patch.object(aggregator_module, "SubmitterAgent", side_effect=_agent_factory),
                mock.patch.object(aggregator_module, "ValidatorAgent", side_effect=_agent_factory),
                mock.patch.object(coordinator, "refresh_workflow_predictions", new=mock.AsyncMock()),
                mock.patch("backend.aggregator.core.context_allocator.context_allocator.set_context_windows"),
            ):
                await coordinator.initialize(
                    user_prompt=kwargs["user_prompt"],
                    submitter_configs=kwargs["submitter_configs"],
                    validator_model=kwargs["validator_model"],
                    user_files=[],
                    skip_stats_load=True,
                    validator_context_window=kwargs["validator_context_window"],
                    validator_max_tokens=kwargs["validator_max_tokens"],
                    validator_provider=kwargs["validator_provider"],
                    validator_supercharge_enabled=kwargs["validator_supercharge_enabled"],
                    validator_supercharge_acceptance_depth=kwargs["validator_supercharge_acceptance_depth"],
                )
        finally:
            for key, value in saved_rag.items():
                setattr(rag_config, key, value)
            # The start route commits a workflow lease and marks the coordinator running.
            workflow_start_guard.release_all()
            aggregator_route.coordinator.is_running = False

        self.assertEqual(configured["aggregator_submitter_1"].supercharge_acceptance_depth, 7)
        self.assertEqual(configured["aggregator_validator"].supercharge_acceptance_depth, 5)
        self.assertEqual(coordinator.validator_supercharge_acceptance_depth, 5)


class CompilerAcceptanceDepthTests(unittest.IsolatedAsyncioTestCase):
    async def test_initialize_depths_reach_compiler_role_configs(self) -> None:
        coordinator = compiler_module.CompilerCoordinator()
        configured = {}

        def capture(role_id, config):
            configured[role_id] = config

        saved = {
            key: getattr(system_config, key)
            for key in (
                "wolfram_alpha_enabled",
                "compiler_writer_context_window",
                "compiler_writer_max_output_tokens",
                "compiler_high_param_context_window",
                "compiler_high_param_max_output_tokens",
                "compiler_validator_context_window",
                "compiler_validator_max_output_tokens",
            )
        }
        try:
            system_config.wolfram_alpha_enabled = False
            for prefix in ("writer", "high_param", "validator"):
                setattr(system_config, f"compiler_{prefix}_context_window", 4096)
                setattr(system_config, f"compiler_{prefix}_max_output_tokens", 512)
            with (
                mock.patch.object(compiler_module.api_client_manager, "configure_role", side_effect=capture),
                mock.patch.object(compiler_module.api_client_manager, "set_model_tracking_callback"),
                mock.patch.object(compiler_module.outline_memory, "initialize", new=mock.AsyncMock()),
                mock.patch.object(compiler_module.paper_memory, "initialize", new=mock.AsyncMock()),
                mock.patch.object(compiler_module.compiler_rejection_log, "initialize", new=mock.AsyncMock()),
                mock.patch.object(compiler_module.compiler_rag_manager, "reset"),
                mock.patch.object(compiler_module.compiler_rag_manager, "initialize", new=mock.AsyncMock()),
                mock.patch.object(compiler_module, "WritingSubmitter", side_effect=_agent_factory),
                mock.patch.object(compiler_module, "HighParamSubmitter", side_effect=_agent_factory),
                mock.patch.object(compiler_module, "CompilerValidator", side_effect=_agent_factory),
                mock.patch.object(coordinator, "refresh_workflow_predictions", new=mock.AsyncMock()),
            ):
                await coordinator.initialize(
                    compiler_prompt="Compile.",
                    validator_model="validator-model",
                    writer_model="writer-model",
                    high_param_model="rigor-model",
                    critique_submitter_model="rigor-model",
                    skip_aggregator_db=True,
                    validator_provider="openrouter",
                    writer_provider="openrouter",
                    high_param_provider="openrouter",
                    validator_supercharge_enabled=True,
                    validator_supercharge_acceptance_depth=4,
                    writer_supercharge_enabled=True,
                    writer_supercharge_acceptance_depth=9,
                    high_param_supercharge_enabled=True,
                    high_param_supercharge_acceptance_depth=6,
                )
        finally:
            for key, value in saved.items():
                setattr(system_config, key, value)

        self.assertEqual(configured["compiler_writer"].supercharge_acceptance_depth, 9)
        self.assertEqual(configured["compiler_high_param"].supercharge_acceptance_depth, 6)
        self.assertEqual(configured["compiler_validator"].supercharge_acceptance_depth, 4)
        self.assertEqual(coordinator.critique_submitter_supercharge_acceptance_depth, 6)


class AcceptanceDepthFingerprintTests(unittest.TestCase):
    def test_default_depth_leaves_route_fingerprints_unchanged(self) -> None:
        legacy = {"model_id": "m", "supercharge_enabled": True}
        self.assertEqual(
            without_blank_temperature(
                {**legacy, "supercharge_acceptance_depth": DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH}
            ),
            legacy,
        )
        self.assertEqual(
            without_blank_temperature({**legacy, "supercharge_acceptance_depth": 5}),
            {**legacy, "supercharge_acceptance_depth": 5},
        )

    def test_proof_recovery_fingerprint_names_depth_only_when_it_matters(self) -> None:
        from backend.autonomous.core.autonomous_coordinator import _supercharge_depth_fingerprint

        self.assertEqual(_supercharge_depth_fingerprint(False, 5), {})
        self.assertEqual(_supercharge_depth_fingerprint(True, DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH), {})
        self.assertEqual(
            _supercharge_depth_fingerprint(True, 5), {"supercharge_acceptance_depth": 5}
        )


if __name__ == "__main__":
    unittest.main()
