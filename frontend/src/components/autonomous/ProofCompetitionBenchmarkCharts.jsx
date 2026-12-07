import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildAxis, contextLabel, formatDuration, formatPercent, formatRange, isStartedRecord, laneKeyOf,
  modelLabel, noveltyLabel, outcomeLabel, roleLabel, roleSlot, routeLabel, shortId, targetMatchLabel,
  wilsonInterval,
} from '../../utils/proofCompetitionBenchmarkStats';

const PROBLEM_PAGE = 30;
const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;
const usage = (value) => (value == null ? 'Unknown' : value.toLocaleString());

/**
 * One tooltip for every chart. Marks publish into a ref-held setter, so moving the
 * pointer re-renders only the tooltip, never the charts.
 */
function useChartTooltip() {
  const store = useRef({ set: () => {} });
  const bind = useCallback((tip) => ({
    onPointerEnter: (event) => store.current.set({ x: event.clientX, y: event.clientY, tip }),
    onPointerMove: (event) => store.current.set({ x: event.clientX, y: event.clientY, tip }),
    onPointerLeave: () => store.current.set(null),
  }), []);
  const bindFocus = useCallback((tip) => ({
    onFocus: (event) => {
      const box = event.currentTarget.getBoundingClientRect();
      store.current.set({ x: box.left + Math.min(box.width / 2, 240), y: box.bottom - 8, tip });
    },
    onBlur: () => store.current.set(null),
  }), []);
  return useMemo(() => ({ store, bind, bindFocus }), [bind, bindFocus]);
}

function ChartTooltip({ store }) {
  const [state, setState] = useState(null);
  useEffect(() => {
    const holder = store.current;
    holder.set = setState;
    return () => { holder.set = () => {}; };
  }, [store]);
  if (!state) return null;
  const width = typeof window === 'undefined' ? 1200 : window.innerWidth;
  const height = typeof window === 'undefined' ? 800 : window.innerHeight;
  const left = Math.max(8, Math.min(state.x + 14, width - 316));
  const below = state.y + 18;
  const style = below > height - 180 ? { left, bottom: height - state.y + 12 } : { left, top: below };
  return <div className="pcb-tooltip" role="presentation" style={style}>
    <div className="pcb-tooltip-title">{state.tip.title}</div>
    {state.tip.rows.map(([label, value]) => <div className="pcb-tooltip-row" key={label}>
      <strong>{value}</strong><span>{label}</span>
    </div>)}
  </div>;
}

const attemptTip = (row, problemLabel) => ({
  title: `${roleLabel(row.competitor_order || 0)} · ${modelLabel(row.configured_route)}`,
  rows: [
    ['result', outcomeLabel(row.outcome)],
    ...(row.outcome === 'verified' ? [['target', targetMatchLabel(row.target_match)], ['novelty', noveltyLabel(row.novelty_tier)]] : []),
    ['wall-clock time', formatDuration(row.elapsed_seconds)],
    ['attempts used', row.attempts_consumed ?? 0],
    ['completed model calls', usage(row.model_calls)],
    ['problem', problemLabel],
  ],
});

/** Non-empty parts of a solve breakdown by whether the intended statement was proved. */
const matchParts = (match) => [
  [match.matched, 'proved the target as stated'],
  [match.different, 'proved a different or narrower statement'],
  [match.unchecked, 'could not be checked against the target'],
  [match.unrecorded, 'without a recorded target check'],
].filter(([count]) => count > 0);

const matchText = (match) => matchParts(match).map(([count, text]) => `${count} ${text}`).join(' · ');

function Tile({ label, value, detail, emphasis = false }) {
  return <div className={`pcb-tile${emphasis ? ' is-emphasis' : ''}`}>
    <div className="pcb-tile-label">{label}</div>
    <div className="pcb-tile-value">{value}</div>
    {detail && <div className="pcb-tile-detail">{detail}</div>}
  </div>;
}

/** Headline numbers: what the backup models solved that the main model did not. */
export function BenchmarkSummary({ stats, report }) {
  const { totals } = stats;
  // A session can change its main model; the pooled count then covers several models.
  const mainWord = totals.mainLanes.length > 1 ? 'a main model' : 'the main model';
  const rescuedDetail = !totals.hasBackupLane
    ? 'No backup model has started a problem in this report.'
    : totals.mainFailed
      ? `of ${plural(totals.mainFailed, 'problem')} ${mainWord} failed`
      : 'The main model has not failed a problem yet.';
  const rescuedMatch = matchParts(totals.rescuedMatch);
  return <div className="pcb-summary">
    <div className="pcb-tiles">
      <Tile emphasis label="Solved by a backup model, not the main model"
        value={totals.hasBackupLane ? totals.rescued : '—'} detail={rescuedDetail} />
      <Tile label="Problems attempted" value={totals.problemsAttempted}
        detail={`${plural(totals.attemptsStarted, 'model run')} started`} />
      <Tile label={`Solved by ${mainWord}`} value={totals.solvedMain}
        detail={totals.solvedMain ? matchText(totals.solvedMainMatch) : `${totals.solved} solved in total`} />
      <Tile label="Unsolved" value={totals.unsolved} detail="Every model that tried used all its attempts." />
      <Tile label="Unfinished" value={totals.unfinished} detail="Running, queued, or interrupted." />
    </div>
    {totals.rescuedByLane.length > 0 && <ul className="pcb-rescue-list" aria-label="Problems solved by each backup model">
      {totals.rescuedByLane.map(({ lane, count }) => <li key={lane.key}>
        <span className={`pcb-swatch pcb-role-${lane.slot}`} aria-hidden="true" />
        <strong>{count}</strong> solved by {lane.role.toLowerCase()} <span className="pcb-muted">{lane.model}</span>
      </li>)}
    </ul>}
    {totals.rescued > 0 && <div className="pcb-match">
      <p><strong>Solved means Lean accepted the proof.</strong> Of the {plural(totals.rescued, 'backup solve')}:</p>
      <ul className="pcb-rescue-list" aria-label="Whether backup solves proved the intended statement">
        {rescuedMatch.map(([count, text]) => <li key={text}><strong>{count}</strong> {text}</li>)}
      </ul>
      {totals.rescuedMatch.unrecorded > 0 && <p className="pcb-muted">Solves recorded before this version did not save whether they proved the intended statement; open the winning proof to check.</p>}
    </div>}
    {totals.mainLanes.length > 1 && <ul className="pcb-rescue-list" aria-label="Backup solves for each main model">
      {totals.mainLanes.map(({ lane, failed, rescued, range }) => <li key={lane.key}>
        <span className={`pcb-swatch pcb-role-${lane.slot}`} aria-hidden="true" />
        <span>Main model <span className="pcb-muted">{lane.model}</span>: <strong>{rescued} of {failed}</strong> failed {failed === 1 ? 'problem' : 'problems'} solved by a backup <span className="pcb-muted">(95% range {formatRange(range)})</span></span>
      </li>)}
    </ul>}
    {totals.mainLanes.length === 1 && <p className="pcb-muted">With {plural(totals.mainLanes[0].failed, 'failed problem')}, the 95% range for the backup solve rate is {formatRange(totals.mainLanes[0].range)}.</p>}
    <p className="pcb-muted pcb-operational">
      Operational totals: {report.attempted} started · {report.verified} verified · {report.secondary_rescues} secondary rescues · {report.unavailable} unavailable · {report.interrupted} interrupted · {report.integrity_rejected || 0} rejected by integrity check
      {totals.notStarted > 0 ? ` · ${totals.notStarted} queued, not started` : ''}
    </p>
  </div>;
}

/** One whole split into parts: who solved each attempted problem. */
function ProblemSplit({ stats, tooltip }) {
  const { totals, lanes } = stats;
  const total = totals.problemsAttempted;
  const parts = [
    { key: 'main', name: 'Solved by main model', count: totals.solvedMain, className: 'pcb-role-0' },
    ...lanes.filter((lane) => lane.order > 0).reduce((merged, lane) => {
      const found = merged.find((part) => part.order === lane.order);
      const count = totals.rescuedByLane.find((entry) => entry.lane === lane)?.count || 0;
      if (found) found.count += count;
      else merged.push({ key: `backup-${lane.order}`, order: lane.order, name: `Solved by ${lane.role.toLowerCase()}`, count, className: `pcb-role-${lane.slot}` });
      return merged;
    }, []),
    { key: 'unsolved', name: 'Unsolved', count: totals.unsolved, className: 'pcb-unsolved' },
    { key: 'unfinished', name: 'Unfinished', count: totals.unfinished, className: 'pcb-unfinished' },
  ].filter((part) => part.count > 0);
  const summary = parts.map((part) => `${part.name}: ${part.count}`).join(', ');
  return <figure className="pcb-card">
    <figcaption>
      <h4>How each problem ended</h4>
      <p className="pcb-muted">{plural(total, 'attempted problem')}</p>
    </figcaption>
    <div className="pcb-split" role="img" aria-label={summary}>
      {parts.map((part) => {
        const share = part.count / total;
        return <div key={part.key} className={`pcb-split-part ${part.className}`} style={{ flexGrow: part.count }}
          {...tooltip.bind({ title: part.name, rows: [['problems', part.count], ['share of attempted problems', formatPercent(share)]] })}>
          {share >= 0.07 && <span>{part.count}</span>}
        </div>;
      })}
    </div>
    <ul className="pcb-legend">
      {parts.map((part) => <li key={part.key}>
        <span className={`pcb-swatch ${part.className}`} aria-hidden="true" />{part.name}
        {part.count / total < 0.07 ? ` (${part.count})` : ''}
      </li>)}
    </ul>
  </figure>;
}

function Axis({ axis, format }) {
  return <div className="pcb-axis" aria-hidden="true">
    {axis.ticks.map((tick) => <span key={tick} style={{ left: `${(tick / axis.max) * 100}%` }}>{format(tick)}</span>)}
  </div>;
}

function OutcomeSegments({ slot, verified, failed, unfinished, max, ticks = 1, tooltip, title }) {
  const total = verified + failed + unfinished;
  const segments = [
    ['solved', verified, `pcb-role-${slot}`],
    ['did not solve', failed, `pcb-role-${slot} is-faded`],
    ['unfinished', unfinished, 'pcb-unfinished'],
  ].filter(([, value]) => value > 0);
  return <div className="pcb-track" style={{ '--pcb-ticks': ticks }}>
    {total > 0 && <div className="pcb-bar" style={{ width: `${(total / max) * 100}%` }}>
      {segments.map(([name, value, className]) => <span key={name} className={`pcb-seg ${className}`}
        style={{ flexGrow: value }} {...tooltip.bind({ title, rows: [[name, value], ['problems started', total]] })} />)}
    </div>}
  </div>;
}

/** One row per configured model lane on a shared problem-count axis. */
function LaneChart({ stats, tooltip }) {
  const lanes = stats.lanes.filter((lane) => lane.started > 0 || lane.notStarted > 0);
  const axis = buildAxis(Math.max(...lanes.map((lane) => lane.started), 1));
  return <figure className="pcb-card">
    <figcaption>
      <h4>Results by model</h4>
      <p className="pcb-muted">Problems each model started. The models faced different problems, so these rows are not a ranking: a backup model only receives problems the model before it failed. The 95% range shows how uncertain each rate is at this sample size.</p>
    </figcaption>
    <div className="pcb-rows">
      {lanes.map((lane) => {
        const rate = formatPercent(lane.solveRate);
        const calls = lane.callsPerAttempt == null ? null
          : `${Number.isInteger(lane.callsPerAttempt) ? lane.callsPerAttempt : lane.callsPerAttempt.toFixed(1)} model ${lane.callsPerAttempt === 1 ? 'call' : 'calls'} per attempt${lane.callsPerAttemptRecorded ? '' : ' (Supercharge)'}`;
        return <div className="pcb-row pcb-lane-row" key={lane.key}>
          <div className="pcb-row-label">
            <strong><span className={`pcb-swatch pcb-role-${lane.slot}`} aria-hidden="true" />{lane.role}</strong>
            <span className="pcb-muted" title={routeLabel(lane.route)}>{lane.model}</span>
            <span className="pcb-muted pcb-pool">{lane.order > 0 ? 'Only problems the model before it failed' : 'First to try each problem'}</span>
          </div>
          <OutcomeSegments slot={lane.slot} verified={lane.verified} failed={lane.failed} unfinished={lane.unfinished}
            max={axis.max} ticks={axis.ticks.length - 1} tooltip={tooltip} title={`${lane.role} · ${lane.model}`} />
          <div className="pcb-row-figure">
            <strong>{lane.started === 0 ? 'Not started' : `${lane.verified} of ${lane.started} solved`}</strong>
            <span className="pcb-muted">
              {rate == null ? 'No completed problems' : `${rate} of completed · 95% range ${formatRange(lane.solveRange)}`}
              {lane.unfinished > 0 ? ` · ${lane.unfinished} unfinished` : ''}
            </span>
            {lane.verified > 0 && <span className="pcb-muted">{matchText(lane.match)}</span>}
            <span className="pcb-muted">
              {[lane.medianSeconds != null ? `median wall-clock ${formatDuration(lane.medianSeconds)}` : null,
                lane.averageSolvedAttempts != null ? `${lane.averageSolvedAttempts.toFixed(1)} attempts per solve` : null,
                calls].filter(Boolean).join(' · ')}
            </span>
          </div>
        </div>;
      })}
      <div className="pcb-row pcb-axis-row"><span /><Axis axis={axis} format={(tick) => tick} /><span /></div>
    </div>
  </figure>;
}

const STATUS_MARK = { solved_main: '✓', rescued: '✓', unsolved: '✕', unfinished: '…' };

/** One row per problem: the main model's run, then each backup's, in order. */
function ProblemChart({ stats, tooltip }) {
  const { problems } = stats;
  const hasTime = problems.some((problem) => problem.totalSeconds != null);
  const [metric, setMetric] = useState(hasTime ? 'time' : 'attempts');
  const [showAll, setShowAll] = useState(false);
  const active = metric === 'time' && hasTime ? 'time' : 'attempts';
  const valueOf = (row) => (active === 'time' ? row.elapsed_seconds : row.attempts_consumed) || 0;
  const totalOf = (problem) => problem.startedAttempts.reduce((sum, row) => sum + valueOf(row), 0);
  const axis = buildAxis(Math.max(...problems.map(totalOf), 1), active === 'time' ? 'time' : 'count');
  const visible = showAll ? problems : problems.slice(0, PROBLEM_PAGE);
  const formatValue = active === 'time' ? formatDuration : (value) => plural(value, 'attempt');
  return <figure className="pcb-card">
    <figcaption className="pcb-caption-row">
      <div>
        <h4>Problem by problem</h4>
        <p className="pcb-muted">Each bar is one model's run on that problem, main model first. A solid bar solved it; a faded bar did not. Time is wall-clock: it includes waiting for Lean and the provider, and a model may work on several problems at once.</p>
      </div>
      {hasTime && <div className="pcb-toggle" role="group" aria-label="Bar length shows">
        {[['time', 'Wall-clock time'], ['attempts', 'Attempts used']].map(([value, text]) => <button key={value} type="button"
          aria-pressed={active === value} onClick={() => setMetric(value)}>{text}</button>)}
      </div>}
    </figcaption>
    <div className="pcb-rows">
      {visible.map((problem) => {
        const total = totalOf(problem);
        const rowTip = {
          title: problem.label,
          rows: [
            ['result', problem.statusText],
            ...(problem.solver ? [['target', targetMatchLabel(problem.targetMatch)]] : []),
            ...problem.startedAttempts.map((row) => [
              `${roleLabel(row.competitor_order || 0).toLowerCase()} (${outcomeLabel(row.outcome).toLowerCase()})`,
              active === 'time' ? formatDuration(row.elapsed_seconds) : plural(row.attempts_consumed || 0, 'attempt'),
            ]),
          ],
        };
        return <div className={`pcb-row pcb-problem-row is-${problem.status}`} key={problem.key} tabIndex={0}
          aria-label={`${problem.label}: ${problem.statusText}`} {...tooltip.bindFocus(rowTip)}>
          <div className="pcb-row-label">
            <strong>{problem.sourceId} · round {problem.roundIndex}</strong>
            <span className="pcb-muted" title={problem.candidateId}>{shortId(problem.candidateId)}</span>
          </div>
          <div className="pcb-track" style={{ '--pcb-ticks': axis.ticks.length - 1 }}>
            {total > 0 && <div className="pcb-bar" style={{ width: `${(total / axis.max) * 100}%` }}>
              {problem.startedAttempts.filter((row) => valueOf(row) > 0).map((row) => <span key={laneKeyOf(row)}
                className={`pcb-seg pcb-role-${roleSlot(row.competitor_order || 0)}${row.outcome === 'verified' ? '' : ' is-faded'}`}
                style={{ flexGrow: valueOf(row) }} {...tooltip.bind(attemptTip(row, problem.label))} />)}
            </div>}
          </div>
          <div className="pcb-row-figure">
            <strong><span className="pcb-status-mark" aria-hidden="true">{STATUS_MARK[problem.status]}</span>{problem.statusText}</strong>
            <span className="pcb-muted">
              {active === 'time' && problem.totalSeconds == null ? 'Time not recorded yet' : formatValue(total)}
              {active === 'time' ? ` · ${plural(problem.totalAttempts, 'attempt')}` : ''}
            </span>
            {problem.targetMatch && problem.targetMatch !== 'matched' && <span className="pcb-muted">{targetMatchLabel(problem.targetMatch)}</span>}
          </div>
        </div>;
      })}
      <div className="pcb-row pcb-axis-row"><span /><Axis axis={axis} format={active === 'time' ? (tick) => (tick ? formatDuration(tick) : '0') : (tick) => tick} /><span /></div>
    </div>
    {problems.length > PROBLEM_PAGE && <button type="button" className="secondary" onClick={() => setShowAll((value) => !value)}>
      {showAll ? `Show first ${PROBLEM_PAGE} problems` : `Show all ${problems.length} problems`}
    </button>}
  </figure>;
}

function ChartLegend({ stats }) {
  const roles = [...new Map(stats.lanes.filter((lane) => lane.started > 0).map((lane) => [lane.order, lane])).values()];
  return <ul className="pcb-legend pcb-legend-shared" aria-label="Chart legend">
    {roles.map((lane) => <li key={lane.order}><span className={`pcb-swatch pcb-role-${lane.slot}`} aria-hidden="true" />{lane.role}</li>)}
    <li><span className="pcb-swatch pcb-role-0 is-faded" aria-hidden="true" />Faded: did not solve</li>
    <li><span className="pcb-swatch pcb-unfinished" aria-hidden="true" />Unfinished</li>
  </ul>;
}

/** Head-to-head for one pair of configured lanes, on the problems both started. */
export function PairComparison({ report, stats, pairIndex, onPairChange, tooltip }) {
  const pair = report.pairwise[pairIndex];
  const laneFor = (score) => stats.lanes.find((lane) => lane.competitorId === score.competitor_id && lane.routeRevision === score.route_revision);
  const name = (score) => {
    const lane = laneFor(score);
    return lane ? `${lane.role} (${lane.model})` : `${score.competitor_id} (${routeLabel(score.configured_route)})`;
  };
  if (!report.pairwise.length) return <p>No competitor pair recorded yet.</p>;
  return <figure className="pcb-card">
    <figcaption className="pcb-caption-row">
      <div>
        <h4>Head to head</h4>
        <p className="pcb-muted">What the later model did on the problems both models actually started. Lanes are as configured; Boost or fallback may change the model used, so inspect the observed effective routes in the breakdown below.</p>
      </div>
      <label className="pcb-field">Compare configured lanes
        <select aria-label="Compare benchmark pair" value={pairIndex} onChange={(event) => onPairChange(Number(event.target.value))}>
          {report.pairwise.map((item, index) => <option key={`${item.left.competitor_key}/${item.right.competitor_key}`} value={index}>
            {name(item.left)} vs {name(item.right)} · {item.shared_problem_count} shared
          </option>)}
        </select>
      </label>
    </figcaption>
    {pair && (pair.shared_problem_count === 0 ? <p>No shared attempted problems.</p> : (() => {
      const later = pair.right;
      const lane = laneFor(later);
      const slot = lane ? lane.slot : 1;
      const completed = later.verified + later.completed_losses;
      return <>
        <p className="pcb-pair-count">{pair.shared_problem_count} shared attempted problems</p>
        <p className="pcb-muted">
          {pair.left.verified === 0
            ? `${name(pair.left)} tried these first and solved none, which is why ${name(later)} received them. The first model's 0 here follows from the fallback order, so it is not shown as a score.`
            : `${name(pair.left)} solved ${pair.left.verified} of these.`}
        </p>
        <div className="pcb-rows">
          <div className="pcb-row pcb-lane-row">
            <div className="pcb-row-label">
              <strong><span className={`pcb-swatch pcb-role-${slot}`} aria-hidden="true" />{lane ? lane.role : later.competitor_id}</strong>
              <span className="pcb-muted">{lane ? lane.model : routeLabel(later.configured_route)}</span>
            </div>
            <OutcomeSegments slot={slot} verified={later.verified} failed={later.completed_losses} unfinished={later.incomplete}
              max={Math.max(pair.shared_problem_count, 1)} tooltip={tooltip} title={name(later)} />
            <div className="pcb-row-figure">
              <strong>{later.verified} of {pair.shared_problem_count} solved</strong>
              <span className="pcb-muted">
                {later.completed_losses} not solved · {later.incomplete} incomplete/interrupted · {completed === 0
                  ? 'No completed opportunities'
                  : `95% range ${formatRange(wilsonInterval(later.verified, completed))}`}
              </span>
            </div>
          </div>
        </div>
        <p className="pcb-rescue-line">
          <strong>Conditional rescue: </strong>
          {pair.conditional_rescue_rate == null
            ? 'No completed shared rescue opportunities'
            : `${pair.conditional_rescue_count} of ${pair.conditional_rescue_opportunities} completed opportunities (${(pair.conditional_rescue_rate * 100).toFixed(1)}%)`}.
          {' '}Interrupted opportunities are excluded from this rate.
        </p>
        <details><summary>Shared-problem details</summary>
          {(pair.shared_records || []).map((row, index) => <p key={index}>{row.source_id} · round {row.round_index} · {row.candidate_id} · {row.competitor_id}: {outcomeLabel(row.outcome)} · context: {contextLabel(row.context_revision)}</p>)}
        </details>
      </>;
    })())}
  </figure>;
}

/** Table view of every recorded outcome: the same data the charts draw. */
export function OutcomeTable({ records }) {
  return <div className="pcb-table-wrap">
    <table className="pcb-table">
      <thead><tr>
        <th scope="col">Problem</th><th scope="col">Model</th><th scope="col">Result</th>
        <th scope="col">Proved the target?</th><th scope="col">Novelty</th>
        <th scope="col" className="is-number">Attempts</th><th scope="col" className="is-number">Model calls</th>
        <th scope="col" className="is-number">Wall-clock time</th>
        <th scope="col" className="is-number">Input tokens</th><th scope="col" className="is-number">Output tokens</th>
        <th scope="col">Proof</th>
      </tr></thead>
      <tbody>
        {records.map((row, index) => <tr key={`${row.execution_id}/${row.candidate_id}/${row.competitor_id}/${row.route_revision}/${index}`}>
          <td title={row.candidate_id}>{row.source_id} · round {row.round_index} · {shortId(row.candidate_id)}</td>
          <td>{roleLabel(row.competitor_order || 0)} · {modelLabel(row.configured_route)}</td>
          <td>{outcomeLabel(row.outcome)}</td>
          <td>{row.outcome === 'verified' ? targetMatchLabel(row.target_match) : '—'}</td>
          <td>{row.outcome === 'verified' ? noveltyLabel(row.novelty_tier) : '—'}</td>
          <td className="is-number">{row.attempts_consumed ?? 0}</td>
          <td className="is-number">{usage(row.model_calls)}</td>
          <td className="is-number">{isStartedRecord(row) ? formatDuration(row.elapsed_seconds) : 'Not started'}</td>
          <td className="is-number">{usage(row.input_tokens)}</td>
          <td className="is-number">{usage(row.output_tokens)}</td>
          <td>{row.proof_id || '—'}</td>
        </tr>)}
      </tbody>
    </table>
  </div>;
}

/** Summary tiles and charts for one report. */
export default function ProofCompetitionBenchmarkCharts({ report, stats, pairIndex, onPairChange }) {
  const tooltip = useChartTooltip();
  const hasProblems = stats.totals.problemsAttempted > 0;
  const body = useMemo(() => <>
    <BenchmarkSummary stats={stats} report={report} />
    {hasProblems ? <>
      <ProblemSplit stats={stats} tooltip={tooltip} />
      <ChartLegend stats={stats} />
      <LaneChart stats={stats} tooltip={tooltip} />
      <ProblemChart stats={stats} tooltip={tooltip} />
    </> : <p>No problem has been started in this report yet, so there is nothing to chart.</p>}
    <PairComparison report={report} stats={stats} pairIndex={pairIndex} onPairChange={onPairChange} tooltip={tooltip} />
  </>, [report, stats, pairIndex, onPairChange, hasProblems, tooltip]);
  return <div className="pcb-charts">
    {body}
    <ChartTooltip store={tooltip.store} />
  </div>;
}
