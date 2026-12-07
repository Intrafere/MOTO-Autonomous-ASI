/**
 * Pure summaries of a proof competition benchmark report for the Benchmarks view.
 * Everything is derived from the report's records; nothing here changes what the
 * backend recorded, and unknown values stay unknown (never zero).
 */

const COMPLETED_LOSSES = new Set(['exhausted', 'integrity_rejected']);
const NOT_STARTED = new Set(['queued', 'skipped']);

const OUTCOME_LABELS = {
  verified: 'Solved (verified by Lean)',
  exhausted: 'Used all attempts',
  integrity_rejected: 'Rejected by integrity check',
  running: 'Running',
  queued: 'Queued',
  interrupted: 'Interrupted',
  unavailable: 'Unavailable',
  cancelled: 'Cancelled',
  skipped: 'Skipped',
};

export const outcomeLabel = (outcome) => OUTCOME_LABELS[outcome] || outcome || 'Unknown';

/** A model lane is "main" at order 0; every later lane is a backup. */
export const roleLabel = (order) => (order > 0 ? `Backup model ${order}` : 'Main model');

/** Chart colour slot for a lane; lanes past the eighth share the last slot. */
export const roleSlot = (order) => Math.min(Math.max(order || 0, 0), 7);

export const routeLabel = (route) => route
  ? `${route.provider} / ${route.model_id}${route.host ? ` (${route.host})` : ''}${route.temperature != null ? ` · temperature ${route.temperature}` : ''}${route.boosted ? ' · Boost' : ''}${route.fallback ? ' · fallback' : ''}${route.supercharge ? ' · Supercharge' : ''}`
  : 'Unknown';

export const modelLabel = (route) => route
  ? `${route.model_id}${route.supercharge ? ' · Supercharge' : ''}`
  : 'Unknown model';

export const shortId = (value) => {
  const text = String(value ?? '');
  return text.length > 10 ? text.slice(0, 8) : text;
};

export const isStartedRecord = (row) => row.started_at != null && !NOT_STARTED.has(row.outcome);

const TARGET_MATCH_LABELS = {
  matched: 'Proved the target as stated',
  different_statement: 'Proved a different or narrower statement',
  unchecked: 'Match to the target could not be checked',
};

/** Whether a solve proved the intended statement. Not recorded stays not recorded. */
export const targetMatchLabel = (value) => TARGET_MATCH_LABELS[value] || 'Match to the target not recorded';

export const noveltyLabel = (tier) => (tier ? String(tier).replace(/_/g, ' ') : 'Not recorded');

/** What verified-proof context a model was shown for a problem. */
export const contextLabel = (revision) => {
  if (!revision) return 'Unknown';
  return revision === 'base_prompt_only'
    ? 'user prompt only (no verified-proof context)'
    : `verified proofs at revision ${revision}`;
};

/** Supercharge runs four candidate calls plus one synthesis call per answer. */
const SUPERCHARGE_CALLS = 5;

/**
 * 95% Wilson score interval for a solve rate. With few problems the true rate
 * could be anywhere in this range, so a small sample cannot rank two models.
 */
export function wilsonInterval(successes, total) {
  if (!total) return null;
  const z = 1.959964;
  const rate = successes / total;
  const denominator = 1 + (z * z) / total;
  const centre = (rate + (z * z) / (2 * total)) / denominator;
  const margin = (z * Math.sqrt((rate * (1 - rate)) / total + (z * z) / (4 * total * total))) / denominator;
  return { low: Math.max(0, centre - margin), high: Math.min(1, centre + margin) };
}

export const formatRange = (interval) => (interval
  ? `${Math.round(interval.low * 100)}–${Math.round(interval.high * 100)}%`
  : null);

/** How many verified rows proved their target, another statement, or were not recorded. */
const matchCounts = (rows) => rows.reduce((counts, row) => {
  if (row.target_match === 'matched') counts.matched += 1;
  else if (row.target_match === 'different_statement') counts.different += 1;
  else if (row.target_match === 'unchecked') counts.unchecked += 1;
  else counts.unrecorded += 1;
  return counts;
}, { matched: 0, different: 0, unchecked: 0, unrecorded: 0 });

const problemKeyOf = (row) => JSON.stringify(
  [row.execution_id, row.source_type, row.source_id, row.round_index, row.candidate_id],
);

export const laneKeyOf = (row) => JSON.stringify([row.competitor_id, row.route_revision]);

const median = (values) => {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

const timeOf = (value) => {
  const parsed = value ? Date.parse(value) : NaN;
  return Number.isNaN(parsed) ? null : parsed;
};

const sumKnown = (rows, field) => {
  const known = rows.map((row) => row[field]).filter((value) => value != null);
  return known.length ? known.reduce((total, value) => total + value, 0) : null;
};

const problemStatus = (attempts) => {
  const solver = attempts.find((row) => row.outcome === 'verified');
  if (solver) return (solver.competitor_order || 0) > 0 ? 'rescued' : 'solved_main';
  if (!attempts.some(isStartedRecord)) return 'not_started';
  const considered = attempts.filter((row) => row.outcome !== 'skipped');
  return considered.every((row) => COMPLETED_LOSSES.has(row.outcome)) ? 'unsolved' : 'unfinished';
};

const problemStatusText = (status, attempts, solver) => {
  if (solver) return `Solved by ${roleLabel(solver.competitor_order || 0).toLowerCase()}`;
  if (status === 'unsolved') return 'Unsolved';
  if (status === 'not_started') return 'Not started';
  const pending = [...attempts].reverse().find(
    (row) => row.outcome !== 'skipped' && !COMPLETED_LOSSES.has(row.outcome),
  );
  return pending
    ? `${roleLabel(pending.competitor_order || 0)} ${outcomeLabel(pending.outcome).toLowerCase()}`
    : 'Unfinished';
};

/**
 * Groups records by problem and by model lane.
 *
 * A problem is `solved_main` or `rescued` (a backup verified it), `unsolved` (every
 * lane that tried it finished without a proof), `unfinished` (running, queued,
 * interrupted, unavailable or cancelled work remains), or `not_started`.
 */
export function buildBenchmarkStats(records = []) {
  const problemMap = new Map();
  const laneMap = new Map();

  records.forEach((row, index) => {
    const order = row.competitor_order || 0;
    const problemKey = problemKeyOf(row);
    if (!problemMap.has(problemKey)) {
      problemMap.set(problemKey, {
        key: problemKey,
        sourceType: row.source_type,
        sourceId: row.source_id,
        roundIndex: row.round_index,
        candidateId: row.candidate_id,
        executionId: row.execution_id,
        firstIndex: index,
        attempts: [],
      });
    }
    problemMap.get(problemKey).attempts.push(row);

    const laneKey = laneKeyOf(row);
    if (!laneMap.has(laneKey)) {
      laneMap.set(laneKey, {
        key: laneKey,
        competitorId: row.competitor_id,
        routeRevision: row.route_revision,
        order,
        slot: roleSlot(order),
        role: roleLabel(order),
        route: row.configured_route,
        model: modelLabel(row.configured_route),
        firstIndex: index,
        rows: [],
      });
    }
    laneMap.get(laneKey).rows.push(row);
  });

  const lanes = [...laneMap.values()].map((lane) => {
    const started = lane.rows.filter(isStartedRecord);
    const verified = started.filter((row) => row.outcome === 'verified');
    const failed = started.filter((row) => COMPLETED_LOSSES.has(row.outcome));
    const finished = [...verified, ...failed];
    const firstStart = Math.min(...started.map((row) => timeOf(row.started_at) ?? Infinity), Infinity);
    // Calls per attempt come from recorded calls; older rows fall back to the
    // fixed Supercharge call count, and otherwise stay unknown.
    const counted = started.filter((row) => row.model_calls != null && row.attempts_consumed > 0);
    const countedAttempts = counted.reduce((total, row) => total + row.attempts_consumed, 0);
    const recordedCalls = countedAttempts
      ? counted.reduce((total, row) => total + row.model_calls, 0) / countedAttempts
      : null;
    return {
      ...lane,
      started: started.length,
      verified: verified.length,
      failed: failed.length,
      unfinished: started.length - verified.length - failed.length,
      notStarted: lane.rows.length - started.length,
      solveRate: finished.length ? verified.length / finished.length : null,
      solveRange: wilsonInterval(verified.length, finished.length),
      match: matchCounts(verified),
      modelCalls: sumKnown(started, 'model_calls'),
      callsPerAttempt: recordedCalls ?? (lane.route?.supercharge ? SUPERCHARGE_CALLS : null),
      callsPerAttemptRecorded: recordedCalls != null,
      averageAttempts: finished.length
        ? finished.reduce((total, row) => total + (row.attempts_consumed || 0), 0) / finished.length
        : null,
      averageSolvedAttempts: verified.length
        ? verified.reduce((total, row) => total + (row.attempts_consumed || 0), 0) / verified.length
        : null,
      medianSeconds: median(finished.map((row) => row.elapsed_seconds).filter((value) => value != null)),
      inputTokens: sumKnown(started, 'input_tokens'),
      outputTokens: sumKnown(started, 'output_tokens'),
      firstStart,
    };
  }).sort((a, b) => a.order - b.order || a.firstStart - b.firstStart || a.firstIndex - b.firstIndex);
  const laneByKey = new Map(lanes.map((lane) => [lane.key, lane]));

  const problems = [...problemMap.values()].map((problem) => {
    const attempts = [...problem.attempts].sort((a, b) => (a.competitor_order || 0) - (b.competitor_order || 0)
      || (timeOf(a.started_at) ?? Infinity) - (timeOf(b.started_at) ?? Infinity));
    const solver = attempts.find((row) => row.outcome === 'verified') || null;
    const status = problemStatus(attempts);
    const startedAttempts = attempts.filter(isStartedRecord);
    const knownSeconds = startedAttempts.map((row) => row.elapsed_seconds).filter((value) => value != null);
    const starts = startedAttempts.map((row) => timeOf(row.started_at)).filter((value) => value != null);
    return {
      ...problem,
      attempts,
      startedAttempts,
      solver,
      solverLane: solver ? laneByKey.get(laneKeyOf(solver)) : null,
      status,
      statusText: problemStatusText(status, attempts, solver),
      targetMatch: solver ? solver.target_match || null : null,
      noveltyTier: solver ? solver.novelty_tier || null : null,
      label: `${problem.sourceId} · round ${problem.roundIndex} · ${shortId(problem.candidateId)}`,
      totalSeconds: knownSeconds.length ? knownSeconds.reduce((total, value) => total + value, 0) : null,
      totalAttempts: startedAttempts.reduce((total, row) => total + (row.attempts_consumed || 0), 0),
      startedAt: starts.length ? Math.min(...starts) : null,
      mainFailed: attempts.some((row) => (row.competitor_order || 0) === 0 && COMPLETED_LOSSES.has(row.outcome))
        && !attempts.some((row) => (row.competitor_order || 0) === 0 && row.outcome === 'verified'),
    };
  }).sort((a, b) => (a.startedAt ?? Infinity) - (b.startedAt ?? Infinity) || a.firstIndex - b.firstIndex);

  const attempted = problems.filter((problem) => problem.status !== 'not_started');
  const count = (status) => attempted.filter((problem) => problem.status === status).length;
  const rescuedByLane = lanes
    .filter((lane) => lane.order > 0)
    .map((lane) => ({
      lane,
      count: attempted.filter((problem) => problem.status === 'rescued' && problem.solverLane === lane).length,
    }))
    .filter((entry) => entry.count > 0)
    .sort((a, b) => b.count - a.count);
  const solvedMain = count('solved_main');
  const rescued = count('rescued');
  // A session can change its main model, so backup solves are also split per main model.
  const mainLanes = lanes.filter((lane) => lane.order === 0).map((lane) => {
    const failedProblems = attempted.filter((problem) => problem.attempts.some(
      (row) => laneKeyOf(row) === lane.key && COMPLETED_LOSSES.has(row.outcome),
    ));
    const rescuedCount = failedProblems.filter((problem) => problem.status === 'rescued').length;
    return {
      lane,
      failed: failedProblems.length,
      rescued: rescuedCount,
      range: wilsonInterval(rescuedCount, failedProblems.length),
    };
  }).filter((entry) => entry.failed > 0);
  const solverRows = (status) => attempted.filter((problem) => problem.status === status).map((problem) => problem.solver);

  return {
    lanes,
    problems: attempted,
    totals: {
      mainLanes,
      rescuedMatch: matchCounts(solverRows('rescued')),
      solvedMainMatch: matchCounts(solverRows('solved_main')),
      problemsAttempted: attempted.length,
      attemptsStarted: records.filter(isStartedRecord).length,
      solvedMain,
      rescued,
      solved: solvedMain + rescued,
      unsolved: count('unsolved'),
      unfinished: count('unfinished'),
      notStarted: problems.length - attempted.length,
      mainFailed: attempted.filter((problem) => problem.mainFailed).length,
      hasBackupLane: lanes.some((lane) => lane.order > 0 && lane.started > 0),
      rescuedByLane,
    },
  };
}

export const formatPercent = (ratio) => (ratio == null ? null : `${Math.round(ratio * 100)}%`);

/** Compact duration: 45s, 10m 7s, 1h 59m. Unknown stays unknown. */
export function formatDuration(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return 'Unknown';
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  if (hours) return minutes ? `${hours}h ${minutes}m` : `${hours}h`;
  return rest ? `${minutes}m ${rest}s` : `${minutes}m`;
}

const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400];
const COUNT_STEPS = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000];

/** Round axis for a horizontal bar chart: at most five steps, ending on a clean value. */
export function buildAxis(maxValue, kind = 'count') {
  const steps = kind === 'time' ? TIME_STEPS : COUNT_STEPS;
  const max = Math.max(maxValue || 0, 1);
  let step = steps.find((candidate) => max / candidate <= 5);
  if (!step) {
    const last = steps[steps.length - 1];
    step = last * Math.ceil(max / last / 5);
  }
  const tickCount = Math.max(1, Math.ceil(max / step));
  return {
    max: tickCount * step,
    ticks: Array.from({ length: tickCount + 1 }, (_, index) => index * step),
  };
}
