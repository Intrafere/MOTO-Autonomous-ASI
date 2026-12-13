"""Which shared-model Aggregator setups run submitters one at a time.

Only one local LM Studio model serving every role is sequential; every other
provider serves parallel calls, so a shared model there keeps the parallel workflow
(one-at-a-time calls would leave all but one copy of a multi-copy server idle).
"""
import pytest

from backend.aggregator.core.coordinator import Coordinator
from backend.shared.models import SubmitterConfig


def _configs(provider, model="shared/model", count=3):
    return [
        SubmitterConfig(
            submitter_id=index,
            provider=provider,
            model_id=model,
            context_window=1000,
            max_output_tokens=100,
        )
        for index in range(1, count + 1)
    ]


@pytest.mark.parametrize(
    "provider",
    ["openrouter", "vllm", "openai_compatible", "openai_codex_oauth", "xai_grok_oauth", "kimi_code", "claude_api"],
)
def test_one_shared_model_on_a_parallel_provider_keeps_the_parallel_workflow(provider):
    coordinator = Coordinator()
    assert coordinator._should_use_single_model_mode(_configs(provider), "shared/model", provider, []) is False


def test_one_lm_studio_model_with_a_single_loaded_copy_runs_roles_one_at_a_time():
    coordinator = Coordinator()
    assert coordinator._should_use_single_model_mode(
        _configs("lm_studio"), "shared/model", "lm_studio", ["shared/model"]
    ) is True


def test_loaded_lm_studio_copies_of_the_shared_model_keep_the_parallel_workflow():
    coordinator = Coordinator()
    loaded = ["shared/model", "shared/model:2", "shared/model:3"]
    assert coordinator._should_use_single_model_mode(
        _configs("lm_studio"), "shared/model", "lm_studio", loaded
    ) is False


def test_lm_studio_submitters_with_a_validator_on_another_provider_run_in_parallel():
    coordinator = Coordinator()
    assert coordinator._should_use_single_model_mode(
        _configs("lm_studio"), "shared/model", "openrouter", []
    ) is False


def test_different_models_always_run_in_parallel():
    coordinator = Coordinator()
    configs = _configs("lm_studio")
    configs[1].model_id = "other/model"
    assert coordinator._should_use_single_model_mode(configs, "shared/model", "lm_studio", []) is False
