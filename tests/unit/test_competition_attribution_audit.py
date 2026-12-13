import pytest

from backend.autonomous.core.proof_competition_reporting import CompetitionReporter, observed_route
from backend.autonomous.memory.proof_competition_benchmarks import ProofCompetitionBenchmarkStore


@pytest.mark.asyncio
async def test_registration_is_exact_occurrence_and_routes_survive_replay(tmp_path):
    (tmp_path / 'session').mkdir()
    route = {'provider': 'openrouter', 'model_id': 'configured'}
    reporter = CompetitionReporter(session_id='session', run_id='run', primary_route=route, secondaries=[route])
    reporter.store = ProofCompetitionBenchmarkStore('session', base_dir=tmp_path)
    event = dict(execution_id='execution', source_type='paper', source_id='paper', round=1,
                 theorem_id='candidate', candidate_fingerprint='candidate', competitor_index=1,
                 route_revision='revision', status='running', attempt_started=True)
    observed = observed_route(dict(effective_provider='lm_studio', effective_model='local',
                                  configured_provider='openrouter', boosted=False, secret='never'))
    variants = [event, {**event, 'execution_id': 'other'}, {**event, 'source_id': 'other'},
                {**event, 'round': 2}, {**event, 'competitor_index': 0},
                {**event, 'route_revision': 'other'}]
    for item in variants:
        await reporter({**item, 'effective_routes': [observed]})
        await reporter({**item, 'status': 'success'})
    await reporter.registered(winner=event, proof_id='winner')
    report = await reporter.store.get_report('run')
    assert sum(row.proof_id == 'winner' for row in report.records) == 1
    winner = next(row for row in report.records if row.proof_id)
    assert winner.execution_id == 'execution' and winner.round_index == 1
    assert winner.effective_routes[0].model_id == 'local'
    assert winner.effective_routes[0].fallback
    assert 'secret' not in observed


@pytest.mark.asyncio
async def test_formalizer_forwards_successful_completion_route(monkeypatch):
    from backend.autonomous.agents.proof_formalization_agent import ProofFormalizationAgent
    from backend.shared.api_client_manager import api_client_manager
    metadata = dict(effective_provider='openrouter', effective_model='boost/model', boosted=True)
    async def complete(**kwargs):
        return {api_client_manager.CALL_METADATA_KEY: metadata,
                'usage': {'prompt_tokens': 120, 'completion_tokens': 30}}
    monkeypatch.setattr(api_client_manager, 'generate_completion', complete)
    agent = ProofFormalizationAgent(model_id='configured', context_window=1000, max_output_tokens=100, role_id='test')
    captured = []
    async def capture(value):
        captured.append(value)
    agent.completion_route_callback = capture
    await agent._generate_with_feedback_retries(prompt='test', retained_attempts=[],
                                                build_prompt=lambda _: 'test', max_input_tokens=900)
    # The call's own usage rides along so the benchmark can total calls and tokens.
    assert captured == [{**metadata, 'usage': {'model_calls': 1, 'input_tokens': 120, 'output_tokens': 30}}]


def test_call_usage_counts_every_supercharge_call_and_keeps_unknown_tokens_unknown():
    from backend.shared.api_client_manager import api_client_manager
    assert api_client_manager.extract_call_usage({}) == {
        'model_calls': 1, 'input_tokens': None, 'output_tokens': None}
    combined = {'model_calls': 5, 'input_tokens': 900, 'output_tokens': None}
    response = {api_client_manager.CALL_METADATA_KEY: {'supercharged': True, 'answer_usage': combined},
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}
    assert api_client_manager.extract_call_usage(response) == combined


def test_boost_is_observed_not_configured_and_missing_metadata_stays_unknown():
    assert observed_route({}) is None
    route = observed_route(dict(effective_provider='openrouter', effective_model='boost/model',
                                configured_provider='openai_codex_oauth', boosted=True))
    assert route['boosted'] and not route['fallback']
    assert route['model_id'] == 'boost/model'


@pytest.mark.asyncio
async def test_supercharge_answer_reports_usage_of_every_role_call_but_no_validator_call():
    import json

    from backend.shared.api_client_manager import APIClientManager
    from backend.shared.models import ModelConfig

    manager = APIClientManager()
    role_config = ModelConfig(provider='openrouter', model_id='model', context_window=64000,
                              max_output_tokens=512, supercharge_enabled=True,
                              supercharge_acceptance_depth=3)
    manager.configure_role('aggregator_submitter_1', role_config)
    manager.configure_role('aggregator_validator', ModelConfig(
        provider='openrouter', model_id='validator', context_window=64000, max_output_tokens=512))
    decisions = iter([True, False, True, True])
    calls = []

    async def once(**kwargs):
        calls.append((kwargs['role_id'], kwargs['task_id']))
        if kwargs['role_id'] == 'aggregator_validator':
            accept = next(decisions)
            content = json.dumps({'decision': 'accept' if accept else 'reject', 'reasoning': 'checked'})
            # Validator calls are the validator's own and never enter the role's usage.
            return {'choices': [{'message': {'content': content}}],
                    'usage': {'prompt_tokens': 1000, 'completion_tokens': 1000}}
        step = sum(role == 'aggregator_submitter_1' for role, _ in calls)
        # One step reports no output count, so that total must stay unknown.
        usage = {'prompt_tokens': 10} if step == 2 else {'prompt_tokens': 10, 'completion_tokens': 3}
        return {'choices': [{'message': {'content': f'answer {step}'}}], 'usage': usage,
                APIClientManager.CALL_METADATA_KEY: {'effective_model': 'model', 'boosted': False}}

    manager._generate_completion_once = once
    manager._determine_boost_mode = lambda task_id: None
    response = await manager._generate_supercharged_completion(
        task_id='task', role_id='aggregator_submitter_1', model='model',
        messages=[{'role': 'user', 'content': 'question'}], role_config=role_config)
    assert sum(role == 'aggregator_submitter_1' for role, _ in calls) == 4
    assert sum(role == 'aggregator_validator' for role, _ in calls) == 4
    assert manager.extract_call_usage(response) == {
        'model_calls': 4, 'input_tokens': 40, 'output_tokens': None}
    assert manager.extract_call_metadata(response)['supercharge_validator_calls'] == 4
