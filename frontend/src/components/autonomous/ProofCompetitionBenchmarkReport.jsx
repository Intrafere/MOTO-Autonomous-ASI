import React, { useEffect, useMemo, useState } from 'react';
import { proofCompetitionBenchmarksAPI } from '../../services/api';
import HelpTooltip from '../HelpTooltip';
import ProofCompetitionBenchmarkCharts, { OutcomeTable } from './ProofCompetitionBenchmarkCharts';
import {
  buildBenchmarkStats, contextLabel, noveltyLabel, outcomeLabel, roleLabel, routeLabel, targetMatchLabel,
} from '../../utils/proofCompetitionBenchmarkStats';
import './ProofCompetitionBenchmarkReport.css';

const usage = (value) => value == null ? 'Unknown' : value.toLocaleString();
const reportKey = (row) => `${row.session_id}/${row.report_id}`;
const reportLabel = (row) => {
  const name = row.report_id === row.session_id ? row.session_id : `${row.session_id} · ${row.report_id}`;
  const updated = row.updated_at ? new Date(row.updated_at) : null;
  const date = updated && !Number.isNaN(updated.getTime()) ? ` · updated ${updated.toLocaleDateString()}` : '';
  return `${name}${date}${row.record_count == null ? '' : ` · ${row.record_count} outcomes`}`;
};

/** Shared live and historical report reader; never starts competition work. */
export default function ProofCompetitionBenchmarkReport({ current = false, api = proofCompetitionBenchmarksAPI }) {
  const [page, setPage] = useState({ reports: [], total: 0 });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState('');
  const [report, setReport] = useState(null);
  const [pairIndex, setPairIndex] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    let alive = true;
    let timer;
    const load = async () => {
      try {
        const next = await api.list({ current, offset, limit: 25 });
        if (!alive) return;
        setPage(next);
        setSelected((previous) => next.reports.some((row) => reportKey(row) === previous)
          ? previous : next.reports[0] ? reportKey(next.reports[0]) : '');
        setError('');
      } catch (err) {
        if (alive) setError(err.message || 'Unable to load benchmarks');
      } finally {
        if (alive) {
          setLoading(false);
          if (current) timer = setTimeout(load, 10000);
        }
      }
    };
    setLoading(true);
    load();
    return () => { alive = false; clearTimeout(timer); };
  }, [api, current, offset, refresh]);

  useEffect(() => {
    let alive = true;
    let timer;
    setReport(null);
    setPairIndex(null);
    if (!selected) return () => { alive = false; };
    const row = page.reports.find((item) => reportKey(item) === selected);
    if (!row) return () => { alive = false; };
    const load = async () => {
      try {
        const next = await api.get(row.session_id, row.report_id);
        if (alive) { setReport(next); setError(''); }
      } catch (err) {
        if (alive) setError(err.message || 'Unable to load report');
      } finally {
        if (alive && current) timer = setTimeout(load, 10000);
      }
    };
    load();
    return () => { alive = false; clearTimeout(timer); };
    // Identity, not polling-created row objects, owns the mounted detail reader.
  }, [api, selected, current, refresh]); // eslint-disable-line react-hooks/exhaustive-deps

  const stats = useMemo(() => (report ? buildBenchmarkStats(report.records) : null), [report]);
  // Open on the pair with the most shared problems; later models often share none.
  const bestPair = useMemo(() => (report?.pairwise || []).reduce(
    (best, item, index, all) => (item.shared_problem_count > all[best].shared_problem_count ? index : best), 0,
  ), [report]);
  const activePair = pairIndex ?? bestPair;
  return <section className="proof-competition-benchmarks" aria-label={current ? 'Current proof competition benchmarks' : 'Proof competition benchmark library'}>
    <header className="pcb-header">
      <div>
        <h3>{current ? 'Current-run Benchmarks' : 'Benchmarks'}</h3>
        <p className="pcb-muted">Proof model competition: what each backup proof model solved after the model before it used all its attempts.</p>
      </div>
      <button type="button" className="secondary" onClick={() => setRefresh((value) => value + 1)}>Refresh benchmarks</button>
    </header>
    {error && <p role="alert">{error}</p>}
    {loading && <p role="status">Loading benchmarks…</p>}
    {!loading && !error && page.reports.length === 0 && <p>No competition benchmark reports. Reports are created only for enabled proof competitions.</p>}
    <div className="pcb-controls">
      {page.reports.length > 0 && <label className="pcb-field">Report <select aria-label="Benchmark report" value={selected} onChange={(event) => setSelected(event.target.value)}>
        {page.reports.map((row) => <option key={reportKey(row)} value={reportKey(row)}>{reportLabel(row)}</option>)}
      </select></label>}
      {!current && <nav aria-label="Benchmark pages">
        <button type="button" className="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 25))}>Previous reports</button>
        <span>{page.total} reports</span>
        <button type="button" className="secondary" disabled={offset + 25 >= page.total} onClick={() => setOffset(offset + 25)}>Next reports</button>
      </nav>}
    </div>
    {report && stats && <>
      <p className="pcb-caveat">
        These are fallback results, not a model ranking: a backup model only tries problems the model before it failed, the models do not get identical inputs, and one run on a few related problems cannot separate two models.
        {' '}How to interpret these benchmarks <HelpTooltip label="Benchmark comparison limitations">{report.caveat} Context differences may be larger when comparing Model 1 with Model 3 or later.</HelpTooltip>
      </p>
      <ProofCompetitionBenchmarkCharts report={report} stats={stats} pairIndex={activePair} onPairChange={setPairIndex} />
      <details className="pcb-details"><summary>All recorded outcomes (table)</summary>
        <OutcomeTable records={report.records} />
      </details>
      <details className="pcb-details"><summary>Problem outcomes, routes, context and error breakdown</summary>
        <div className="pcb-records">
          {report.records.map((row, index) => <article key={`${row.execution_id}/${row.candidate_id}/${row.competitor_id}/${row.route_revision}/${index}`}>
            <h4>{roleLabel(row.competitor_order || 0)} · {outcomeLabel(row.outcome)}</h4>
            <p>Problem {row.candidate_id} · lane {row.competitor_id}</p>
            <p>{row.source_type}: {row.source_id} · round {row.round_index} · execution {row.execution_id} · route revision {row.route_revision}</p>
            <p>Started: {row.started_at || 'Not started'} · Finished: {row.finished_at || 'Not finished'} · Attempts consumed: {row.attempts_consumed} · Wall-clock elapsed: {row.elapsed_seconds == null ? 'Unknown' : `${row.elapsed_seconds}s`}</p>
            <p>Configured: {routeLabel(row.configured_route)}</p>
            <p>Effective: {row.effective_routes.length ? row.effective_routes.map(routeLabel).join('; ') : 'Unknown — not attributed to configured model'}</p>
            <p>Tokens: input {usage(row.input_tokens)} · output {usage(row.output_tokens)}</p>
            <p>Completed model calls: {usage(row.model_calls)}</p>
            {row.outcome === 'verified' && <p>Target: {targetMatchLabel(row.target_match)} · Novelty: {noveltyLabel(row.novelty_tier)}</p>}
            <p>Proof context: {contextLabel(row.context_revision)} · Supports: {row.support_ids.length ? row.support_ids.join(', ') : 'Unknown / not recorded'}</p>
            {row.interruption_kind && <p>Error category: {row.interruption_kind}</p>}
            {row.proof_id && <p>Winning proof: {row.proof_id}</p>}
          </article>)}
        </div>
      </details>
    </>}
  </section>;
}
