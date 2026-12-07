import { expect, test } from 'vitest';
import {
  buildAxis, buildBenchmarkStats, contextLabel, formatDuration, formatPercent, formatRange, targetMatchLabel,
  wilsonInterval,
} from './proofCompetitionBenchmarkStats';

const route = (model) => ({ provider: 'provider', model_id: model });
let clock = 0;
const record = (candidate, order, outcome, extra = {}) => ({
  execution_id: 'run', source_type: 'brainstorm', source_id: 'topic_001', round_index: 1,
  candidate_id: candidate, competitor_id: `competitor_${order}`, competitor_order: order,
  route_revision: `rev-${order}`, configured_route: route(order ? 'backup-model' : 'main-model'),
  outcome, attempts_consumed: 0, elapsed_seconds: null,
  started_at: ['queued', 'skipped'].includes(outcome) || extra.unstarted ? null : new Date(Date.UTC(2026, 0, 1, 0, clock++)).toISOString(),
  ...extra,
});

const records = [
  record('a', 0, 'verified', { attempts_consumed: 2, elapsed_seconds: 600 }),
  record('b', 0, 'exhausted', { attempts_consumed: 5, elapsed_seconds: 7200 }),
  record('b', 1, 'verified', { attempts_consumed: 3, elapsed_seconds: 300 }),
  record('c', 0, 'exhausted', { attempts_consumed: 5, elapsed_seconds: 3600 }),
  record('c', 1, 'exhausted', { attempts_consumed: 5, elapsed_seconds: 900 }),
  record('d', 0, 'exhausted', { attempts_consumed: 5, elapsed_seconds: 1800 }),
  record('d', 1, 'running', { attempts_consumed: 1 }),
  record('e', 0, 'integrity_rejected', { attempts_consumed: 4, elapsed_seconds: 60 }),
  record('e', 1, 'unavailable', { unstarted: true }),
  record('f', 0, 'queued'),
];

test('counts problems a backup model solved that the main model did not', () => {
  const { totals, problems } = buildBenchmarkStats(records);
  expect(totals).toMatchObject({
    problemsAttempted: 5, solvedMain: 1, rescued: 1, solved: 2, unsolved: 1, unfinished: 2,
    notStarted: 1, mainFailed: 4, hasBackupLane: true, attemptsStarted: 8,
  });
  expect(totals.rescuedByLane.map(({ lane, count }) => [lane.role, lane.model, count]))
    .toEqual([['Backup model 1', 'backup-model', 1]]);
  expect(problems.map((problem) => [problem.candidateId, problem.status, problem.statusText])).toEqual([
    ['a', 'solved_main', 'Solved by main model'],
    ['b', 'rescued', 'Solved by backup model 1'],
    ['c', 'unsolved', 'Unsolved'],
    ['d', 'unfinished', 'Backup model 1 running'],
    ['e', 'unfinished', 'Backup model 1 unavailable'],
  ]);
  expect(problems[1]).toMatchObject({ totalSeconds: 7500, totalAttempts: 8 });
});

test('scores each lane on completed problems only and keeps unknown values unknown', () => {
  const { lanes } = buildBenchmarkStats(records);
  expect(lanes.map((lane) => lane.role)).toEqual(['Main model', 'Backup model 1']);
  expect(lanes[0]).toMatchObject({ started: 5, verified: 1, failed: 4, unfinished: 0, notStarted: 1, solveRate: 0.2 });
  expect(lanes[1]).toMatchObject({ started: 3, verified: 1, failed: 1, unfinished: 1, notStarted: 1, solveRate: 0.5 });
  expect(lanes[1].averageSolvedAttempts).toBe(3);
  expect(lanes[1].medianSeconds).toBe(600);
  expect(lanes[1].inputTokens).toBeNull();

  const interrupted = buildBenchmarkStats([record('x', 0, 'interrupted')]);
  expect(interrupted.lanes[0].solveRate).toBeNull();
  expect(interrupted.totals).toMatchObject({ problemsAttempted: 1, unfinished: 1, hasBackupLane: false, mainFailed: 0 });
  expect(formatPercent(interrupted.lanes[0].solveRate)).toBeNull();
});

test('separates proving the target from Lean accepting some proof, per main model', () => {
  const lane = (order, model, supercharge = false) => ({
    competitor_id: `competitor_${order}`, competitor_order: order, route_revision: `rev-${model}`,
    configured_route: { ...route(model), supercharge },
  });
  const first = lane(0, 'first-main');
  const second = lane(0, 'second-main');
  const backup = lane(1, 'backup-model', true);
  const rows = [
    record('a', 0, 'exhausted', first),
    record('a', 1, 'verified', { ...backup, target_match: 'matched', novelty_tier: 'novel_variant', attempts_consumed: 2 }),
    record('b', 0, 'exhausted', second),
    record('b', 1, 'verified', { ...backup, target_match: 'different_statement', attempts_consumed: 1 }),
    record('c', 0, 'exhausted', second),
    record('c', 1, 'verified', { ...backup, attempts_consumed: 1 }),
    record('d', 0, 'exhausted', second),
    record('d', 1, 'exhausted', { ...backup, attempts_consumed: 5 }),
    record('e', 0, 'verified', { ...second, target_match: 'unchecked', attempts_consumed: 3, model_calls: 4 }),
  ];
  const { totals, lanes, problems } = buildBenchmarkStats(rows);
  expect(totals.rescued).toBe(3);
  expect(totals.rescuedMatch).toEqual({ matched: 1, different: 1, unchecked: 0, unrecorded: 1 });
  expect(totals.solvedMainMatch).toEqual({ matched: 0, different: 0, unchecked: 1, unrecorded: 0 });
  expect(totals.mainLanes.map(({ lane: main, failed, rescued }) => [main.model, failed, rescued]))
    .toEqual([['first-main', 1, 1], ['second-main', 3, 2]]);
  expect(problems.map((problem) => problem.targetMatch)).toEqual(['matched', 'different_statement', null, null, 'unchecked']);
  expect(problems[0].noveltyTier).toBe('novel_variant');
  expect(targetMatchLabel(null)).toBe('Match to the target not recorded');

  const byModel = Object.fromEntries(lanes.map((entry) => [entry.model, entry]));
  // Recorded calls win; unrecorded Supercharge rows use its fixed five calls; otherwise unknown.
  expect(byModel['second-main']).toMatchObject({ callsPerAttempt: 4 / 3, callsPerAttemptRecorded: true });
  expect(byModel['backup-model · Supercharge']).toMatchObject({ callsPerAttempt: 5, callsPerAttemptRecorded: false });
  expect(byModel['first-main'].callsPerAttempt).toBeNull();
  expect(formatRange(byModel['backup-model · Supercharge'].solveRange)).toBe('30–95%');
});

test('gives a wide range for a perfect score on few problems', () => {
  expect(wilsonInterval(0, 0)).toBeNull();
  expect(formatRange(null)).toBeNull();
  expect(formatRange(wilsonInterval(6, 6))).toBe('61–100%');
  expect(formatRange(wilsonInterval(0, 6))).toBe('0–39%');
  expect(formatRange(wilsonInterval(60, 60))).toBe('94–100%');
  expect(contextLabel('base_prompt_only')).toMatch(/user prompt only/);
  expect(contextLabel('12')).toBe('verified proofs at revision 12');
  expect(contextLabel(null)).toBe('Unknown');
});

test('reports nothing attempted when only queued work exists', () => {
  const { totals, problems } = buildBenchmarkStats([record('q', 0, 'queued')]);
  expect(problems).toEqual([]);
  expect(totals).toMatchObject({ problemsAttempted: 0, notStarted: 1, rescued: 0 });
});

test('formats durations and builds round axes', () => {
  expect(formatDuration(null)).toBe('Unknown');
  expect([45, 607, 3600, 7145].map(formatDuration)).toEqual(['45s', '10m 7s', '1h', '1h 59m']);
  expect(buildAxis(9027, 'time')).toEqual({ max: 10800, ticks: [0, 3600, 7200, 10800] });
  expect(buildAxis(10)).toEqual({ max: 10, ticks: [0, 2, 4, 6, 8, 10] });
  expect(buildAxis(0).max).toBe(1);
});
