import React from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, test, vi } from 'vitest';
import ProofCompetitionBenchmarkReport from './ProofCompetitionBenchmarkReport';

afterEach(cleanup);
const route = { provider: 'provider', model_id: 'model' };
const score = (id) => ({ competitor_key: id, competitor_id: id, configured_route: route, verified: 0, completed_losses: 0, incomplete: 0, solve_rate: null });
const report = {
  attempted: 0, verified: 0, secondary_rescues: 0, unavailable: 1, interrupted: 0,
  caveat: 'Conditional fallback; supporting context evolves. Unknown usage is not zero.',
  pairwise: [{ left: score('primary'), right: score('secondary'), shared_problem_count: 0, problem_keys: [] }],
  records: [{ execution_id: 'e', candidate_id: 'c', competitor_id: 'secondary', route_revision: 'v1',
    outcome: 'unavailable', source_type: 'paper', source_id: 'p', round_index: 1, attempts_consumed: 0,
    configured_route: route, effective_routes: [], support_ids: [], interruption_kind: 'provider_cooldown' }],
};

test('shows unknown usage, empty intersections and unavailable separately', async () => {
  const api = { list: vi.fn().mockResolvedValue({ reports: [{ session_id: 's', report_id: 'r', record_count: 1 }], total: 1 }), get: vi.fn().mockResolvedValue(report) };
  render(<ProofCompetitionBenchmarkReport api={api} />);
  expect(await screen.findByText('No shared attempted problems.')).toBeInTheDocument();
  expect(screen.queryByText(/0.0%/)).not.toBeInTheDocument();
  expect(screen.getByText('Tokens: input Unknown · output Unknown')).toBeInTheDocument();
  expect(screen.getByText(/not attributed to configured model/)).toBeInTheDocument();
  expect(screen.getByText('Error category: provider_cooldown')).toBeInTheDocument();
  expect(api.get).toHaveBeenCalledWith('s', 'r');
  fireEvent.mouseEnter(screen.getByRole('button', { name: 'Benchmark comparison limitations' }));
  expect(screen.getByText(/Context differences may be larger/)).toHaveTextContent('Model 1 with Model 3 or later');
});

test('does not display interrupted-only opportunities as zero percent', async () => {
  const interrupted = { ...report, pairwise: [{ ...report.pairwise[0], shared_problem_count: 1 }] };
  const api = { list: vi.fn().mockResolvedValue({ reports: [{ session_id: 's', report_id: 'r' }], total: 1 }), get: vi.fn().mockResolvedValue(interrupted) };
  render(<ProofCompetitionBenchmarkReport api={api} />);
  await screen.findByText('1 shared attempted problems');
  expect(screen.getAllByText(/No completed opportunities/)).toHaveLength(1);
  expect(screen.queryByText(/0.0%/)).not.toBeInTheDocument();
});

const lane = (order, model) => ({ competitor_id: `competitor_${order}`, competitor_order: order, route_revision: `rev-${model}`, configured_route: { provider: 'provider', model_id: model } });
const attempt = (candidate, who, outcome, minute, extra = {}) => ({
  execution_id: 'e', source_type: 'brainstorm', source_id: 'topic_001', round_index: 1, candidate_id: candidate,
  ...who, outcome, started_at: `2026-01-01T00:${String(minute).padStart(2, '0')}:00Z`, attempts_consumed: 5,
  elapsed_seconds: 3600, effective_routes: [], support_ids: [], ...extra,
});
const main = lane(0, 'main-model');
const otherMain = lane(0, 'other-main');
const backup = lane(1, 'backup-model');
const pairScore = (who, verified, losses) => ({ ...who, competitor_key: who.route_revision, verified, completed_losses: losses, incomplete: 0, solve_rate: verified / (verified + losses || 1) });
const rescueReport = {
  attempted: 5, verified: 3, secondary_rescues: 2, unavailable: 0, interrupted: 0, integrity_rejected: 0, caveat: 'Caveat.',
  pairwise: [
    { left: pairScore(otherMain, 0, 0), right: pairScore(main, 0, 0), shared_problem_count: 0, problem_keys: [] },
    { left: pairScore(main, 0, 2), right: pairScore(backup, 2, 0), shared_problem_count: 2, problem_keys: ['a', 'b'],
      conditional_rescue_count: 2, conditional_rescue_opportunities: 2, conditional_rescue_rate: 1 },
  ],
  records: [
    attempt('aaaa', main, 'exhausted', 1),
    attempt('aaaa', backup, 'verified', 2, { attempts_consumed: 2, elapsed_seconds: 600, proof_id: 'proof_001',
      target_match: 'matched', novelty_tier: 'novel_formulation', model_calls: 10 }),
    attempt('bbbb', main, 'exhausted', 3),
    attempt('bbbb', backup, 'verified', 4, { attempts_consumed: 1, elapsed_seconds: 300,
      target_match: 'different_statement', model_calls: 5 }),
    attempt('cccc', main, 'verified', 5, { attempts_consumed: 3, elapsed_seconds: 900 }),
  ],
};

test('leads with the problems a backup model solved that the main model did not', async () => {
  const api = { list: vi.fn().mockResolvedValue({ reports: [{ session_id: 's', report_id: 's', record_count: 5 }], total: 1 }), get: vi.fn().mockResolvedValue(rescueReport) };
  render(<ProofCompetitionBenchmarkReport api={api} />);
  const tile = (await screen.findByText('Solved by a backup model, not the main model')).closest('.pcb-tile');
  expect(tile).toHaveTextContent('2');
  expect(tile).toHaveTextContent('of 2 problems the main model failed');
  // A perfect score on two problems is not shown as a bare 100%.
  expect(tile).not.toHaveTextContent('%');
  expect(screen.getByText(/With 2 failed problems, the 95% range for the backup solve rate is 34–100%/)).toBeInTheDocument();
  // Lean accepting a proof is reported apart from proving the intended statement.
  const match = screen.getByLabelText('Whether backup solves proved the intended statement');
  expect(match).toHaveTextContent('1 proved the target as stated');
  expect(match).toHaveTextContent('1 proved a different or narrower statement');
  expect(screen.getByLabelText('Problems solved by each backup model')).toHaveTextContent('2 solved by backup model 1 backup-model');
  expect(screen.getByRole('img', { name: 'Solved by main model: 1, Solved by backup model 1: 2' })).toBeInTheDocument();
  // Once in "Results by model" and once in the head-to-head view.
  expect(screen.getAllByText('2 of 2 solved')).toHaveLength(2);
  expect(screen.getByText('Only problems the model before it failed')).toBeInTheDocument();
  expect(screen.getByText(/100% of completed · 95% range 34–100%/)).toBeInTheDocument();
  expect(screen.getByText(/5 model calls per attempt$/)).toBeInTheDocument();
  expect(screen.getByLabelText('topic_001 · round 1 · aaaa: Solved by backup model 1')).toBeInTheDocument();
  expect(screen.getByRole('option', { name: 's · 5 outcomes' })).toBeInTheDocument();
});

test('opens the comparison with shared problems and switches the bar measure', async () => {
  const api = { list: vi.fn().mockResolvedValue({ reports: [{ session_id: 's', report_id: 'r' }], total: 1 }), get: vi.fn().mockResolvedValue(rescueReport) };
  render(<ProofCompetitionBenchmarkReport api={api} />);
  expect(await screen.findByText('2 shared attempted problems')).toBeInTheDocument();
  expect(screen.getByLabelText('Compare benchmark pair')).toHaveValue('1');
  expect(screen.getByText(/2 of 2 completed opportunities \(100\.0%\)/)).toBeInTheDocument();
  // The first model's zero on shared problems follows from the fallback order.
  expect(screen.getByText(/tried these first and solved none/)).toBeInTheDocument();
  expect(screen.queryByText(/completed losses/)).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Wall-clock time' })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByRole('columnheader', { name: 'Proved the target?' })).toBeInTheDocument();
  expect(screen.getByRole('cell', { name: 'Proved a different or narrower statement' })).toBeInTheDocument();
  expect(screen.getByText('1h 10m · 7 attempts')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Attempts used' }));
  expect(screen.getByRole('button', { name: 'Attempts used' })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByText('7 attempts')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Compare benchmark pair'), { target: { value: '0' } });
  expect(screen.getByText('No shared attempted problems.')).toBeInTheDocument();
  expect(screen.getByRole('columnheader', { name: 'Input tokens' })).toBeInTheDocument();
  expect(screen.getAllByRole('cell', { name: 'Unknown' }).length).toBeGreaterThan(0);
});

test('current mode requests session-filtered reports and exposes empty state', async () => {
  const api = { list: vi.fn().mockResolvedValue({ reports: [], total: 0 }), get: vi.fn() };
  render(<ProofCompetitionBenchmarkReport current api={api} />);
  expect(await screen.findByText(/No competition benchmark reports/)).toBeInTheDocument();
  expect(api.list).toHaveBeenCalledWith({ current: true, offset: 0, limit: 25 });
  expect(api.get).not.toHaveBeenCalled();
});

test('historical pagination requests the next bounded page', async () => {
  const api = { list: vi.fn().mockResolvedValue({ reports: [], total: 30 }), get: vi.fn() };
  render(<ProofCompetitionBenchmarkReport api={api} />);
  await screen.findByText('30 reports');
  fireEvent.click(screen.getByText('Next reports'));
  expect(api.list).toHaveBeenLastCalledWith({ current: false, offset: 25, limit: 25 });
});
