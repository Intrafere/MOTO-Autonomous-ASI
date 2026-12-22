import React from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import DirectorEpisodeHistory, {
  EPISODE_REFRESH_DEBOUNCE_MS,
  earlierSessionOfSelection,
  proofEventSessionId,
} from './DirectorEpisodeHistory';

const { runtime, modalProps, wsHandlers } = vi.hoisted(() => ({
  runtime: {},
  modalProps: { current: null },
  wsHandlers: new Map(),
}));

vi.mock('../../services/websocket', () => ({
  websocket: {
    on: vi.fn((name, callback) => {
      if (!wsHandlers.has(name)) wsHandlers.set(name, new Set());
      wsHandlers.get(name).add(callback);
      return () => wsHandlers.get(name)?.delete(callback);
    }),
  },
}));

function emit(name, data) {
  (wsHandlers.get(name) || new Set()).forEach((callback) => callback(data));
}
vi.mock('../LatexRenderer', () => ({
  default: ({ content, documentId }) => <div data-testid="renderer" data-document={documentId}>{content}</div>,
}));
vi.mock('../../hooks/useProofCheckRuntime', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    isProofRunBusy: () => false,
    useProofCheckRuntime: () => runtime,
  };
});
vi.mock('./ProofRunStatusControls', () => ({ default: () => null }));
vi.mock('./ProofCheckModeModal', () => ({
  default: (props) => {
    modalProps.current = props;
    return <button type="button" onClick={() => props.onConfirm('one_round')}>Confirm proof check</button>;
  },
}));

const PROVE_LABEL = 'Try to prove with Lean 4 theorem prover';
const OLD = 'old_goal_2026-12-01_10-00';
const NEWER = 'newer_goal_2026-12-02_10-00';

const oldProof = {
  proof_id: 'proof_001',
  run_id: OLD,
  theorem_name: 'old_theorem',
  theorem_statement: 'theorem old_theorem : True',
  source_type: 'brainstorm',
  source_id: 'topic_001',
  lean_code: 'theorem old_theorem : True := trivial',
  novelty_tier: 'mathematical_discovery',
  novel: true,
  proof_set_revision: 3,
};

function makeApi() {
  return {
    getDirectorEpisodes: vi.fn().mockResolvedValue({
      episodes: [
        {
          episode: 1,
          session_id: OLD,
          sub_goal: 'First focus',
          brainstorms: [{ topic_id: 'topic_001', topic_prompt: 'Old brainstorm topic', status: 'complete', submission_count: 4 }],
          papers: [{ paper_id: 'paper_001', title: 'Old paper title', word_count: 1200, session_id: OLD }],
          pruned_papers: [],
          proofs: [{ proof_id: 'proof_001', theorem_name: 'old_theorem' }],
        },
        {
          episode: 2,
          session_id: NEWER,
          sub_goal: 'Second focus',
          brainstorms: [],
          papers: [],
          pruned_papers: [],
          proofs: [],
        },
      ],
    }),
    getBrainstorm: vi.fn().mockResolvedValue({ content: 'Old ideas' }),
    deleteBrainstorm: vi.fn().mockResolvedValue({ success: true }),
    getHistoryPaper: vi.fn().mockResolvedValue({ content: 'Old paper body' }),
    deleteHistoryPaper: vi.fn().mockResolvedValue({ success: true }),
    deleteAllPrunedPapers: vi.fn().mockResolvedValue({ success: true }),
    getHistoryPaperCritiques: vi.fn().mockResolvedValue({ critiques: [] }),
    generateHistoryPaperCritique: vi.fn().mockResolvedValue({}),
    getPrunedPaperHistory: vi.fn().mockResolvedValue({ papers: [] }),
    getPrunedHistoryPaper: vi.fn().mockResolvedValue({}),
    getCurrentSession: vi.fn().mockResolvedValue({ is_active: true, session_id: 'active_session' }),
    getProofs: vi.fn().mockResolvedValue({ proofs: [oldProof], proof_set_revision: 3 }),
    getNovelProofs: vi.fn().mockResolvedValue({ proofs: [oldProof] }),
    getProofStatus: vi.fn().mockResolvedValue({ lean4_enabled: true, lean4_path: 'lean', workspace_ready: true }),
    getProofDependencies: vi.fn().mockResolvedValue({ depends_on: [], depended_on_by: [], mathlib_depended_on_by: [] }),
    getProofGraph: vi.fn().mockResolvedValue({ nodes: [], edges_moto: [], edges_mathlib: [] }),
    getProofLeanSource: vi.fn().mockResolvedValue(oldProof.lean_code),
    getProofCertificate: vi.fn().mockResolvedValue({}),
    getProofNoveltyGroup: vi.fn().mockResolvedValue({}),
    getMasterProofBundle: vi.fn().mockResolvedValue({}),
    updateProofLiveContext: vi.fn().mockResolvedValue({}),
    updateProofLiveContextBulk: vi.fn().mockResolvedValue({}),
  };
}

function groupHeaders() {
  return screen.getAllByRole('button').filter((button) => (
    button.className === 'director-episode-group-header'
  ));
}

async function expandAll() {
  for (const header of groupHeaders()) {
    if (header.getAttribute('aria-expanded') === 'false') {
      await act(async () => { fireEvent.click(header); });
    }
  }
}

async function renderHistory(kind, api = makeApi(), { expand = true, props = {} } = {}) {
  await act(async () => {
    render(<DirectorEpisodeHistory kind={kind} api={api} episode={3} capabilities={{}} {...props} />);
  });
  if (expand) await expandAll();
  return api;
}

beforeEach(() => {
  wsHandlers.clear();
  modalProps.current = null;
  runtime.proofStatus = { lean4_enabled: true, lean4_path: 'lean' };
  runtime.getSourceState = vi.fn(() => null);
  runtime.queueManualProofCheck = vi.fn().mockResolvedValue({ proof_run_id: 'run-1' });
  runtime.stopProofRun = vi.fn().mockResolvedValue({});
  runtime.manualCheckEnabled = true;
  runtime.manualCheckReason = '';
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

test('episodes are grouped newest first, start collapsed, and open to show everything', async () => {
  await renderHistory('brainstorms', makeApi(), { expand: false });
  const headers = groupHeaders();
  expect(headers.map((header) => header.textContent)).toEqual([
    `Episode 2 · 0 brainstormsSession: ${NEWER}`,
    `Episode 1 · 1 brainstormsSession: ${OLD}`,
  ]);
  expect(headers.every((header) => header.getAttribute('aria-expanded') === 'false')).toBe(true);
  expect(screen.queryByText('Old brainstorm topic')).not.toBeInTheDocument();
  await act(async () => { fireEvent.click(headers[1]); });
  expect(headers[1]).toHaveAttribute('aria-expanded', 'true');
  expect(screen.getByText('Episode focus: First focus')).toBeInTheDocument();
  expect(screen.getByText('Old brainstorm topic')).toBeInTheDocument();
  await act(async () => { fireEvent.click(headers[1]); });
  expect(screen.queryByText('Old brainstorm topic')).not.toBeInTheDocument();
  expect(screen.queryByText(/read-only/i)).not.toBeInTheDocument();
});

test('collapsed proof groups load no proofs until opened', async () => {
  const api = await renderHistory('proofs', makeApi(), { expand: false });
  expect(api.getProofs).not.toHaveBeenCalled();
  await act(async () => { fireEvent.click(groupHeaders()[1]); });
  await waitFor(() => expect(api.getProofs).toHaveBeenCalledWith('autonomous', OLD));
  expect(api.getProofs).not.toHaveBeenCalledWith('autonomous', NEWER);
});

test('nothing renders without earlier episodes', async () => {
  const api = makeApi();
  api.getDirectorEpisodes.mockResolvedValue({ episodes: [] });
  const { container } = await act(async () => render(
    <DirectorEpisodeHistory kind="brainstorms" api={api} episode={1} />,
  ));
  expect(container).toBeEmptyDOMElement();
});

test('an earlier brainstorm renders with BrainstormList bound to its session', async () => {
  const api = await renderHistory('brainstorms');
  expect(runtime.getSourceState).toHaveBeenCalledWith('brainstorm', `${OLD}:topic_001`, 'autonomous');
  fireEvent.click(screen.getByText('Old brainstorm topic'));
  await waitFor(() => expect(api.getBrainstorm).toHaveBeenCalledWith('topic_001', OLD));
  await waitFor(() => expect(screen.getByTestId('renderer')).toHaveAttribute(
    'data-document', `brainstorm:${OLD}:topic_001`,
  ));

  fireEvent.click(screen.getByRole('button', { name: PROVE_LABEL }));
  expect(modalProps.current.sourceId).toBe(`${OLD}:topic_001`);
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Confirm proof check' })); });
  expect(runtime.queueManualProofCheck).toHaveBeenCalledWith(expect.objectContaining({
    sourceType: 'brainstorm', sourceId: `${OLD}:topic_001`, scope: 'autonomous',
  }));
  expect(screen.queryByText(/read-only/i)).not.toBeInTheDocument();
});

test('an earlier paper renders with PaperLibrary bound to its session', async () => {
  const api = await renderHistory('papers');
  fireEvent.click(screen.getByText('Old paper title'));
  await waitFor(() => expect(api.getHistoryPaper).toHaveBeenCalledWith(OLD, 'paper_001'));
  await waitFor(() => expect(runtime.getSourceState).toHaveBeenCalledWith('paper', `${OLD}:paper_001`, 'autonomous'));
  expect(runtime.getSourceState).not.toHaveBeenCalledWith('paper', 'paper_001', 'autonomous');
  await waitFor(() => expect(api.getPrunedPaperHistory).toHaveBeenCalled());
  expect(api.getCurrentSession).not.toHaveBeenCalled();
  expect(screen.queryByText(/read-only/i)).not.toBeInTheDocument();
});

test('earlier proofs render with MathematicalProofs and every proof call carries the session', async () => {
  const api = await renderHistory('proofs');
  await waitFor(() => expect(screen.getByText('Episode 1 proofs')).toBeInTheDocument());
  await waitFor(() => expect(api.getProofs).toHaveBeenCalledWith('autonomous', OLD));
  expect(api.getProofs).toHaveBeenCalledWith('autonomous', NEWER);
  expect(api.getProofs).not.toHaveBeenCalledWith('autonomous');
  expect(api.getProofs.mock.calls.every((call) => call[1] === OLD || call[1] === NEWER)).toBe(true);
  expect(screen.queryByText(/read-only/i)).not.toBeInTheDocument();
});

test('events of the current session never reload earlier episodes', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const api = await renderHistory('proofs');
    await waitFor(() => expect(api.getProofs).toHaveBeenCalledTimes(2));
    const listings = api.getDirectorEpisodes.mock.calls.length;
    await act(async () => {
      emit('novel_proof_discovered', { proof_id: 'proof_009', source_id: 'topic_001' });
      emit('proof_check_complete', { session_id: 'active_session', source_id: 'topic_002' });
      emit('known_proof_verified', { source_id: 'active_session:topic_003' });
      await vi.advanceTimersByTimeAsync(EPISODE_REFRESH_DEBOUNCE_MS * 2);
    });
    expect(api.getDirectorEpisodes).toHaveBeenCalledTimes(listings);
    expect(api.getProofs).toHaveBeenCalledTimes(2);
  } finally {
    vi.useRealTimers();
  }
});

test('events naming an earlier session reload that episode once, debounced', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const api = await renderHistory('proofs');
    await waitFor(() => expect(api.getProofs).toHaveBeenCalledTimes(2));
    const listings = api.getDirectorEpisodes.mock.calls.length;
    await act(async () => {
      emit('proof_verified', { session_id: OLD, source_id: `${OLD}:topic_001` });
      emit('novel_proof_discovered', { session_id: OLD, proof_id: 'proof_002' });
      emit('proof_check_complete', { source_id: `${OLD}:topic_001` });
    });
    expect(api.getDirectorEpisodes).toHaveBeenCalledTimes(listings);
    await act(async () => { await vi.advanceTimersByTimeAsync(EPISODE_REFRESH_DEBOUNCE_MS + 10); });
    await waitFor(() => expect(api.getDirectorEpisodes).toHaveBeenCalledTimes(listings + 1));
    const oldLoads = api.getProofs.mock.calls.filter((call) => call[1] === OLD).length;
    const newerLoads = api.getProofs.mock.calls.filter((call) => call[1] === NEWER).length;
    expect(oldLoads).toBe(2);
    expect(newerLoads).toBe(1);
  } finally {
    vi.useRealTimers();
  }
});

test('a proof selected in an earlier session opens that episode and only it expands the proof', async () => {
  const api = makeApi();
  const newerProof = { ...oldProof, run_id: NEWER, theorem_statement: 'theorem newer_theorem : True' };
  api.getProofs.mockImplementation((scope, sessionId) => Promise.resolve({
    proofs: [sessionId === NEWER ? newerProof : oldProof],
    proof_set_revision: 3,
  }));
  await renderHistory('proofs', api, {
    expand: false,
    props: { selectedProofId: 'proof_001', selectedProofSessionId: OLD },
  });
  const [newerHeader, oldHeader] = groupHeaders();
  expect(oldHeader).toHaveAttribute('aria-expanded', 'true');
  expect(newerHeader).toHaveAttribute('aria-expanded', 'false');
  await waitFor(() => expect(document.getElementById(`proof-details-${OLD}-proof_001`)).not.toBeNull());
  await act(async () => { fireEvent.click(newerHeader); });
  await waitFor(() => expect(screen.getByText('theorem newer_theorem : True')).toBeInTheDocument());
  expect(document.getElementById(`proof-details-${NEWER}-proof_001`)).toBeNull();
});

test('proofEventSessionId reads session_id, else a composite source', () => {
  expect(proofEventSessionId({ session_id: 'S1', source_id: 'S2:topic_001' })).toBe('S1');
  expect(proofEventSessionId({ source_id: 'S2:topic_001' })).toBe('S2');
  expect(proofEventSessionId({ source_id: 'topic_001' })).toBe('');
  expect(proofEventSessionId(null)).toBe('');
});

test('earlierSessionOfSelection keeps only sessions other than the active one', async () => {
  const api = { getCurrentSession: vi.fn().mockResolvedValue({ is_active: true, session_id: 'ACTIVE' }) };
  await expect(earlierSessionOfSelection('', api)).resolves.toBe('');
  expect(api.getCurrentSession).not.toHaveBeenCalled();
  await expect(earlierSessionOfSelection('ACTIVE', api)).resolves.toBe('');
  await expect(earlierSessionOfSelection(OLD, api)).resolves.toBe(OLD);
  api.getCurrentSession.mockRejectedValue(new Error('down'));
  await expect(earlierSessionOfSelection('ACTIVE', api)).resolves.toBe('ACTIVE');
});
