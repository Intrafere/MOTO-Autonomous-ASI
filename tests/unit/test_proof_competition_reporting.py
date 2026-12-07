import pytest

from backend.autonomous.core.proof_competition_reporting import CompetitionReporter
from backend.autonomous.memory.proof_competition_benchmarks import ProofCompetitionBenchmarkStore


@pytest.mark.asyncio
async def test_reporter_persists_shared_attempts_and_registration(tmp_path):
    (tmp_path / 'session').mkdir()
    route = {'provider': 'openrouter', 'model_id': 'model', 'context_window': 1000, 'max_output_tokens': 100}
    reporter = CompetitionReporter(session_id='session', run_id='run', primary_route=route, secondaries=[route])
    reporter.store = ProofCompetitionBenchmarkStore('session', base_dir=tmp_path)
    event = {'run_id': 'run', 'source_type': 'brainstorm', 'source_id': 'topic', 'round': 1,
             'theorem_id': 'candidate', 'route_revision': 'revision', 'competitor_index': 0,
             'status': 'running', 'attempts_consumed': 0, 'attempt_started': True}
    await reporter(event)
    await reporter({**event, 'status': 'eligible', 'attempts_consumed': 1})
    resumed = (await reporter.store.get_report('run')).records[0]
    assert resumed.outcome == 'running'
    assert resumed.started_at is not None
    await reporter({**event, 'status': 'exhausted', 'attempts_consumed': 5})
    await reporter({**event, 'competitor_index': 1})
    await reporter({**event, 'competitor_index': 1, 'status': 'success', 'attempts_consumed': 1})
    await reporter.registered(winner={**event, 'candidate_fingerprint': 'candidate', 'competitor_index': 1}, proof_id='proof')
    report = await reporter.store.get_report('run')
    assert report.pairwise[0].shared_problem_count == 1
    assert report.secondary_rescues == 1
    assert next(row for row in report.records if row.competitor_order == 1).proof_id == 'proof'
    assert all(row.input_tokens is None and row.effective_routes == [] for row in report.records)
    await reporter({**event, 'theorem_id': 'preflight', 'status': 'eligible', 'attempt_started': False})
    await reporter({**event, 'theorem_id': 'preflight', 'status': 'unavailable', 'attempt_started': False})
    preflight = next(row for row in (await reporter.store.get_report('run')).records if row.candidate_id == 'preflight')
    assert preflight.started_at is None
    await reporter({**event, 'status': 'running'})
    assert next(row for row in (await reporter.store.get_report('run')).records if row.competitor_order == 0).outcome == 'exhausted'


@pytest.mark.asyncio
async def test_integrity_rejection_withdraws_the_win(tmp_path):
    """Lean-accepted code that fails the integrity check is a loss, not a rescue."""
    (tmp_path / 'session').mkdir()
    route = {'provider': 'openrouter', 'model_id': 'model', 'context_window': 1000, 'max_output_tokens': 100}
    reporter = CompetitionReporter(session_id='session', run_id='run', primary_route=route, secondaries=[route])
    reporter.store = ProofCompetitionBenchmarkStore('session', base_dir=tmp_path)
    event = {'run_id': 'run', 'source_type': 'brainstorm', 'source_id': 'topic', 'round': 1,
             'theorem_id': 'candidate', 'route_revision': 'revision', 'competitor_index': 0,
             'status': 'running', 'attempts_consumed': 0, 'attempt_started': True}
    await reporter(event)
    await reporter({**event, 'status': 'exhausted', 'attempts_consumed': 5})
    await reporter({**event, 'competitor_index': 1})
    await reporter({**event, 'competitor_index': 1, 'status': 'success', 'attempts_consumed': 1})
    winner = {**event, 'candidate_fingerprint': 'candidate', 'competitor_index': 1}
    assert (await reporter.store.get_report('run')).secondary_rescues == 1

    await reporter.integrity_rejected(winner=winner, category='fake_proof_device')
    report = await reporter.store.get_report('run')
    secondary = next(row for row in report.records if row.competitor_order == 1)
    assert secondary.outcome == 'integrity_rejected'
    assert secondary.interruption_kind == 'fake_proof_device'
    assert (report.verified, report.secondary_rescues, report.integrity_rejected) == (0, 0, 1)
    pair = report.pairwise[0]
    assert (pair.conditional_rescue_count, pair.conditional_rescue_opportunities) == (0, 1)
    assert pair.right.completed_losses == 1 and pair.right.solve_rate == 0

    # The withdrawn win stays withdrawn: replayed events and registration do nothing.
    await reporter({**event, 'competitor_index': 1, 'status': 'success', 'attempts_consumed': 1})
    await reporter.registered(winner=winner, proof_id='proof')
    secondary = next(row for row in (await reporter.store.get_report('run')).records if row.competitor_order == 1)
    assert secondary.outcome == 'integrity_rejected' and secondary.proof_id is None


@pytest.mark.asyncio
async def test_reporter_records_usage_context_and_whether_the_win_matched_its_target(tmp_path):
    from backend.autonomous.core.proof_competition_reporting import add_usage, target_match
    (tmp_path / 'session').mkdir()
    route = {'provider': 'openrouter', 'model_id': 'model', 'context_window': 1000, 'max_output_tokens': 100}
    reporter = CompetitionReporter(session_id='session', run_id='run', primary_route=route, secondaries=[route])
    reporter.store = ProofCompetitionBenchmarkStore('session', base_dir=tmp_path)
    event = {'run_id': 'run', 'source_type': 'brainstorm', 'source_id': 'topic', 'round': 1,
             'theorem_id': 'candidate', 'route_revision': 'revision', 'competitor_index': 0,
             'status': 'running', 'attempts_consumed': 0, 'attempt_started': True, 'context_revision': '7'}
    usage = add_usage({}, {'model_calls': 1, 'input_tokens': 100, 'output_tokens': 20})
    usage = add_usage(usage, {'model_calls': 5, 'input_tokens': 400, 'output_tokens': 80})
    assert usage == {'model_calls': 6, 'input_tokens': 500, 'output_tokens': 100}
    await reporter({**event, 'usage': usage})
    # An event without usage or context keeps what was already recorded.
    await reporter({**event, 'status': 'exhausted', 'attempts_consumed': 5, 'context_revision': None})
    backup = {**event, 'competitor_index': 1, 'context_revision': 'base_prompt_only'}
    await reporter({**backup, 'usage': add_usage({}, {'model_calls': 1, 'input_tokens': None, 'output_tokens': 9})})
    await reporter({**backup, 'status': 'success', 'attempts_consumed': 1})
    await reporter.registered(winner={**backup, 'candidate_fingerprint': 'candidate'}, proof_id='proof',
                              alignment_category='statement_downshifted', novelty_tier='novel_formulation')
    report = await reporter.store.get_report('run')
    primary, secondary = sorted(report.records, key=lambda row: row.competitor_order)
    assert (primary.model_calls, primary.input_tokens, primary.output_tokens) == (6, 500, 100)
    assert (primary.context_revision, primary.target_match) == ('7', None)
    # A call without a token count leaves that total unknown, never zero.
    assert (secondary.model_calls, secondary.input_tokens, secondary.output_tokens) == (1, None, 9)
    assert secondary.context_revision == 'base_prompt_only'
    assert (secondary.target_match, secondary.novelty_tier) == ('different_statement', 'novel_formulation')
    # Lean accepted it, but it is not counted as a rescue of the intended statement.
    assert (report.secondary_rescues, report.secondary_rescues_matched) == (1, 0)

    assert [target_match(name) for name in ('statement_alignment', 'statement_downshifted',
                                           'statement_alignment_uncertain', 'ok')] == [
        'matched', 'different_statement', 'unchecked', 'unchecked']
    # Usage that was never recorded stays unknown once counting could only be partial.
    assert add_usage(None, {'model_calls': 1, 'input_tokens': 1, 'output_tokens': 1}) is None
    unknown = add_usage({'model_calls': 1, 'input_tokens': None, 'output_tokens': 2},
                        {'model_calls': 1, 'input_tokens': 5, 'output_tokens': 3})
    assert unknown == {'model_calls': 2, 'input_tokens': None, 'output_tokens': 5}
