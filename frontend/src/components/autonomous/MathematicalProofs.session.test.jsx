import React from 'react';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, test, vi } from 'vitest';
import MathematicalProofs from './MathematicalProofs';
import { makeSessionScopedAutonomousApi } from '../../utils/sessionScopedApi';

const listeners = new Map();
vi.mock('../../services/websocket', () => ({
  websocket: {
    on: vi.fn((name, callback) => {
      listeners.set(name, callback);
      return () => listeners.delete(name);
    }),
  },
}));

const runtime = {
  queueManualProofCheck: vi.fn(),
  getSourceState: vi.fn(() => null),
  stopProofRun: vi.fn(),
};
vi.mock('../../hooks/useProofCheckRuntime', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    useProofCheckRuntime: () => ({
      proofStatus: { lean4_enabled: true, lean4_path: 'lean' },
      queueManualProofCheck: runtime.queueManualProofCheck,
      getSourceState: runtime.getSourceState,
      manualCheckEnabled: true,
      manualCheckReason: '',
      stopProofRun: runtime.stopProofRun,
    }),
  };
});

vi.mock('../../utils/downloadHelpers', () => ({ downloadTextFile: vi.fn() }));

const SESSION = 'earlier_session_2026-12-01_10-00';

const proof = {
  proof_id: 'proof_001',
  run_id: SESSION,
  theorem_name: 'earlier_theorem',
  theorem_statement: 'theorem earlier_theorem : True',
  source_type: 'brainstorm',
  source_id: 'topic_001',
  lean_code: 'theorem earlier_theorem : True := by trivial',
  novelty_tier: 'mathematical_discovery',
  novel: true,
  proof_set_revision: 7,
};

function buildBaseApi() {
  return {
    getProofs: vi.fn().mockResolvedValue({ proofs: [proof], proof_set_revision: 7 }),
    getProofStatus: vi.fn().mockResolvedValue({ lean4_enabled: true, lean4_path: 'lean', workspace_ready: true }),
    getBrainstorms: vi.fn().mockResolvedValue({ brainstorms: [{ topic_id: 'topic_999', topic_prompt: 'active' }] }),
    getPapers: vi.fn().mockResolvedValue({ papers: [] }),
    getProofDependencies: vi.fn().mockResolvedValue({ depends_on: [], depended_on_by: [], mathlib_depended_on_by: [] }),
    getProofGraph: vi.fn().mockResolvedValue({ nodes: [], edges_moto: [], edges_mathlib: [] }),
    getProofLeanSource: vi.fn().mockResolvedValue(proof.lean_code),
    getProofCertificate: vi.fn().mockResolvedValue({ proof_id: proof.proof_id }),
    getProofNoveltyGroup: vi.fn().mockResolvedValue({}),
    getMasterProofBundle: vi.fn().mockResolvedValue({}),
    updateProofLiveContext: vi.fn().mockResolvedValue({ proof_set_revision: 8 }),
    updateProofLiveContextBulk: vi.fn().mockResolvedValue({ proof_set_revision: 8 }),
    getCurrentSession: vi.fn().mockResolvedValue({ is_active: true, session_id: 'active_session' }),
  };
}

function sessionApi(base) {
  return makeSessionScopedAutonomousApi(base, SESSION, {
    brainstorms: [{ topic_id: 'topic_001', topic_prompt: 'Earlier topic' }],
    papers: [{ paper_id: 'paper_002', title: 'Earlier paper', status: 'complete' }],
  });
}

beforeEach(() => {
  listeners.clear();
  runtime.queueManualProofCheck.mockReset().mockResolvedValue({});
  runtime.getSourceState.mockReset().mockReturnValue(null);
});

test('an earlier session reads, downloads, and graphs its own proof store', async () => {
  const base = buildBaseApi();
  const user = userEvent.setup();
  render(<MathematicalProofs api={sessionApi(base)} sessionId={SESSION} />);

  expect(await screen.findByText(proof.theorem_statement)).toBeInTheDocument();
  expect(base.getProofs).toHaveBeenCalledWith('autonomous', SESSION);
  expect(base.getBrainstorms).not.toHaveBeenCalled();
  expect(screen.queryByText(/read-only/i)).not.toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'View Details' }));
  await waitFor(() => expect(base.getProofDependencies).toHaveBeenCalledWith('proof_001', 'autonomous', SESSION));
  await user.click(screen.getAllByRole('button', { name: 'Download .lean' })[0]);
  expect(base.getProofLeanSource).toHaveBeenCalledWith('proof_001', 'autonomous', SESSION);
  await user.click(screen.getByRole('button', { name: /certificate/i }));
  expect(base.getProofCertificate).toHaveBeenCalledWith('proof_001', 'autonomous', SESSION);

  await user.click(screen.getByRole('button', { name: 'Graph' }));
  await waitFor(() => expect(base.getProofGraph).toHaveBeenCalledWith('autonomous', SESSION));
});

test('an earlier session prunes through its own store', async () => {
  const base = buildBaseApi();
  const user = userEvent.setup();
  render(<MathematicalProofs api={sessionApi(base)} sessionId={SESSION} />);

  await user.click(await screen.findByRole('checkbox', { name: /Select proof .*\(proof_001\)/ }));
  await user.click(screen.getByRole('button', { name: 'Bulk prune' }));
  await user.click(screen.getByRole('button', { name: 'Confirm prune' }));
  await waitFor(() => expect(base.updateProofLiveContextBulk).toHaveBeenCalledWith(
    expect.objectContaining({ scope: 'autonomous', proofSetRevision: 7, sessionId: SESSION })
  ));
});

test('proof checks on an earlier session name that session in their source', async () => {
  const base = buildBaseApi();
  const user = userEvent.setup();
  render(<MathematicalProofs api={sessionApi(base)} sessionId={SESSION} />);

  expect(await screen.findByRole('option', { name: /topic_001 - Earlier topic/ })).toBeInTheDocument();
  expect(screen.queryByRole('option', { name: /topic_999/ })).not.toBeInTheDocument();
  await waitFor(() => expect(runtime.getSourceState).toHaveBeenCalledWith(
    'brainstorm', `${SESSION}:topic_001`, 'autonomous'
  ));

  await user.click(screen.getByRole('button', { name: 'Search For More Mathematical Proofs' }));
  await user.click(await screen.findByRole('button', { name: 'Start proof check' }));
  await waitFor(() => expect(runtime.queueManualProofCheck).toHaveBeenCalledWith(
    expect.objectContaining({ sourceType: 'brainstorm', sourceId: `${SESSION}:topic_001`, scope: 'autonomous' })
  ));
});

test('live-context events refresh only the view of the session they name', async () => {
  const earlierBase = buildBaseApi();
  const currentApi = buildBaseApi();
  render(
    <>
      <MathematicalProofs api={sessionApi(earlierBase)} sessionId={SESSION} />
      <MathematicalProofs api={currentApi} />
    </>
  );
  await waitFor(() => expect(earlierBase.getProofs).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(currentApi.getProofs).toHaveBeenCalledTimes(1));
  // Both views subscribe; the map keeps the last one, so drive each handler directly.
  const handlers = vi.mocked((await import('../../services/websocket')).websocket.on).mock.calls
    .filter(([name]) => name === 'proof_live_context_updated')
    .map(([, callback]) => callback);
  const fire = async (data) => {
    await act(async () => {
      await Promise.all(handlers.map((callback) => callback(data)));
    });
  };

  await fire({ scope: 'autonomous', session_id: SESSION });
  expect(earlierBase.getProofs).toHaveBeenCalledTimes(2);
  expect(currentApi.getProofs).toHaveBeenCalledTimes(1);

  await fire({ scope: 'autonomous', session_id: 'active_session' });
  expect(earlierBase.getProofs).toHaveBeenCalledTimes(2);
  expect(currentApi.getProofs).toHaveBeenCalledTimes(2);

  await fire({ scope: 'autonomous', session_id: 'some_other_session' });
  expect(earlierBase.getProofs).toHaveBeenCalledTimes(2);
  expect(currentApi.getProofs).toHaveBeenCalledTimes(2);

  await fire({ scope: 'autonomous' });
  expect(earlierBase.getProofs).toHaveBeenCalledTimes(2);
  expect(currentApi.getProofs).toHaveBeenCalledTimes(3);
});

test('proof detail element ids do not collide between the current and an earlier view', async () => {
  const user = userEvent.setup();
  render(
    <>
      <MathematicalProofs api={sessionApi(buildBaseApi())} sessionId={SESSION} />
      <MathematicalProofs api={buildBaseApi()} />
    </>
  );
  await waitFor(() => expect(screen.getAllByRole('button', { name: 'View Details' })).toHaveLength(2));
  const [earlierToggle, currentToggle] = screen.getAllByRole('button', { name: 'View Details' });
  expect(earlierToggle).toHaveAttribute('aria-controls', `proof-details-${SESSION}-proof_001`);
  expect(currentToggle).toHaveAttribute('aria-controls', 'proof-details-current-proof_001');
  await user.click(earlierToggle);
  await user.click(currentToggle);
  expect(document.getElementById(`proof-details-${SESSION}-proof_001`)).not.toBeNull();
  expect(document.getElementById('proof-details-current-proof_001')).not.toBeNull();
});

test("the current graph ignores an earlier session's dependency event", async () => {
  const user = userEvent.setup();
  const base = buildBaseApi();
  const { rerender } = render(<MathematicalProofs api={base} proofScope="autonomous" />);
  await screen.findByText(proof.theorem_statement);
  await user.click(screen.getByRole('button', { name: 'Graph' }));
  await waitFor(() => expect(base.getProofGraph).toHaveBeenCalledTimes(1));
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });

  // A check pinned to an earlier episode keeps its plain source ID; only its
  // session_id tells it apart. An unknown proof would otherwise refetch the graph.
  const earlierEvent = { session_id: SESSION, source_type: 'brainstorm', source_id: 'topic_001', proof_id: 'proof_009', dependencies: [] };
  rerender(<MathematicalProofs api={base} proofScope="autonomous" latestDependencyEvent={earlierEvent} />);
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
  expect(base.getProofGraph).toHaveBeenCalledTimes(1);

  const activeEvent = { ...earlierEvent, session_id: 'active_session' };
  rerender(<MathematicalProofs api={base} proofScope="autonomous" latestDependencyEvent={activeEvent} />);
  await waitFor(() => expect(base.getProofGraph).toHaveBeenCalledTimes(2));
  // The reload includes the event, so it is not applied again (no refetch loop).
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 50)); });
  expect(base.getProofGraph).toHaveBeenCalledTimes(2);
});

test('the dependency graph finishes loading and shows its proofs', async () => {
  const user = userEvent.setup();
  const base = buildBaseApi();
  base.getProofGraph.mockResolvedValue({
    nodes: [{ proof_id: 'proof_001', theorem_name: 'graph_node_theorem', novelty_tier: 'mathematical_discovery' }],
    edges_moto: [],
    edges_mathlib: [],
  });
  const { container } = render(<MathematicalProofs api={base} proofScope="autonomous" />);
  await screen.findByText(proof.theorem_statement);
  await user.click(screen.getByRole('button', { name: 'Graph' }));
  await waitFor(() => expect(container.querySelector('svg')).not.toBeNull());
  expect(screen.queryByText('Loading proof dependency graph...')).not.toBeInTheDocument();
  expect(base.getProofGraph).toHaveBeenCalledTimes(1);
});
