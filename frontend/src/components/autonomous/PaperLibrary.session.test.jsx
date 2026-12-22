import React from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import PaperLibrary from './PaperLibrary';
import { makeSessionScopedAutonomousApi } from '../../utils/sessionScopedApi';
import { downloadPDFViaBackend } from '../../utils/downloadHelpers';

const hoisted = vi.hoisted(() => ({
  handlers: {},
  getSourceState: null,
  queueManualProofCheck: null,
  critiqueProps: null,
}));

vi.mock('../../services/websocket', () => ({
  websocket: {
    on: vi.fn((event, handler) => {
      hoisted.handlers[event] = handler;
      return () => { delete hoisted.handlers[event]; };
    }),
    off: vi.fn(),
  },
}));
vi.mock('../PaperProofViewer', () => ({
  default: ({ documentId, content }) => <div data-testid="viewer" data-document={documentId}>{content}</div>,
  PaperProofMetrics: () => null,
}));
vi.mock('../PaperCritiqueModal', () => ({
  default: (props) => {
    hoisted.critiqueProps = props;
    return null;
  },
}));
vi.mock('../../utils/downloadHelpers', async (importOriginal) => ({
  ...(await importOriginal()),
  downloadPDFViaBackend: vi.fn(async () => {}),
}));
vi.mock('../../hooks/useProofCheckRuntime', () => ({
  isProofRunBusy: () => false,
  useProofCheckRuntime: () => ({
    getSourceState: hoisted.getSourceState,
    manualCheckEnabled: true,
    manualCheckReason: '',
    queueManualProofCheck: hoisted.queueManualProofCheck,
    stopProofRun: vi.fn(),
  }),
}));
vi.mock('./ProofRunStatusControls', () => ({ default: () => null }));
vi.mock('./ProofCheckModeModal', () => ({
  default: ({ sourceId, onConfirm }) => (
    <button type="button" data-source={sourceId} onClick={() => onConfirm('one_round')}>
      Confirm proof check
    </button>
  ),
}));

const SESSION = 'earlier_session_2026-12-01_10-00';
const PAPER = {
  paper_id: 'paper_001',
  session_id: SESSION,
  title: 'Earlier Paper',
  abstract: 'An abstract.',
  status: 'complete',
};

function makeBase(overrides = {}) {
  return {
    getHistoryPaper: vi.fn().mockResolvedValue({ content: 'Earlier body', outline: '', title: 'Earlier Paper' }),
    getAutonomousPaper: vi.fn().mockResolvedValue({ content: 'Current body', outline: '', title: 'Current' }),
    getCurrentSession: vi.fn().mockResolvedValue({ is_active: true, session_id: 'active_session' }),
    getPrunedPaperHistory: vi.fn().mockResolvedValue({ papers: [] }),
    getPrunedHistoryPaper: vi.fn().mockResolvedValue({ content: 'Pruned body', outline: '', title: 'Pruned' }),
    deleteHistoryPaper: vi.fn().mockResolvedValue({ success: true }),
    deletePaper: vi.fn().mockResolvedValue({ success: true }),
    deleteAllPrunedPapers: vi.fn().mockResolvedValue({ success: true }),
    prunePapersBatch: vi.fn().mockResolvedValue({ pruned_count: 1 }),
    getHistoryPaperCritiques: vi.fn().mockResolvedValue({ critiques: [] }),
    generateHistoryPaperCritique: vi.fn().mockResolvedValue({ success: true }),
    getPaperCritiques: vi.fn(),
    generatePaperCritique: vi.fn(),
    ...overrides,
  };
}

function renderSession(base, papers = [PAPER]) {
  const onRefresh = vi.fn().mockResolvedValue(undefined);
  render(
    <PaperLibrary
      papers={papers}
      onRefresh={onRefresh}
      api={makeSessionScopedAutonomousApi(base, SESSION, { papers })}
      capabilities={{ pdf_download_available: true }}
      sessionId={SESSION}
    />,
  );
  return onRefresh;
}

async function expand(base) {
  fireEvent.click(screen.getByText('Earlier Paper'));
  await waitFor(() => expect(base.getHistoryPaper).toHaveBeenCalledWith(SESSION, 'paper_001'));
  await screen.findByText('Earlier body');
}

beforeEach(() => {
  hoisted.handlers = {};
  hoisted.getSourceState = vi.fn(() => null);
  hoisted.queueManualProofCheck = vi.fn().mockResolvedValue({});
  hoisted.critiqueProps = null;
  vi.spyOn(console, 'error').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  downloadPDFViaBackend.mockClear();
});

test('expanding an earlier session paper reads that session and keeps its translation key', async () => {
  const base = makeBase();
  renderSession(base);
  await expand(base);

  expect(base.getAutonomousPaper).not.toHaveBeenCalled();
  expect(base.getCurrentSession).not.toHaveBeenCalled();
  expect(screen.getByTestId('viewer')).toHaveAttribute('data-document', `paper:${SESSION}:paper_001`);
});

test('proof checks on an earlier session paper use its composite source everywhere', async () => {
  const base = makeBase();
  renderSession(base);
  await expand(base);

  expect(hoisted.getSourceState).toHaveBeenCalledWith('paper', `${SESSION}:paper_001`, 'autonomous');
  expect(hoisted.getSourceState).not.toHaveBeenCalledWith('paper', 'paper_001', 'autonomous');

  fireEvent.click(screen.getByRole('button', { name: 'Try to prove with Lean 4 theorem prover' }));
  const confirm = screen.getByRole('button', { name: 'Confirm proof check' });
  expect(confirm).toHaveAttribute('data-source', `${SESSION}:paper_001`);
  fireEvent.click(confirm);
  await waitFor(() => expect(hoisted.queueManualProofCheck).toHaveBeenCalledWith(expect.objectContaining({
    sourceType: 'paper',
    sourceId: `${SESSION}:paper_001`,
    scope: 'autonomous',
  })));
});

test('single prune, bulk prune and delete-all-pruned act on the earlier session', async () => {
  const pruned = { paper_id: 'paper_009', session_id: SESSION, title: 'Old Pruned', abstract: '' };
  const otherPruned = { paper_id: 'paper_010', session_id: 'active_session', title: 'Active Pruned', abstract: '' };
  const base = makeBase({
    getPrunedPaperHistory: vi.fn().mockResolvedValue({ papers: [pruned, otherPruned] }),
  });
  const onRefresh = renderSession(base);

  expect(await screen.findByText('Old Pruned')).toBeInTheDocument();
  expect(screen.queryByText('Active Pruned')).not.toBeInTheDocument();
  expect(screen.getByText('Pruned Papers: 1')).toBeInTheDocument();

  fireEvent.click(screen.getByLabelText('Select Earlier Paper for batch pruning'));
  fireEvent.click(screen.getByRole('button', { name: /prune selected/i }));
  fireEvent.click(screen.getByRole('button', { name: 'Prune 1' }));
  await waitFor(() => expect(base.prunePapersBatch).toHaveBeenCalledWith([
    { session_id: SESSION, paper_id: 'paper_001' },
  ]));

  await expand(base);
  fireEvent.click(screen.getByRole('button', { name: 'Prune' }));
  fireEvent.click(screen.getByRole('button', { name: 'Yes' }));
  await waitFor(() => expect(base.deleteHistoryPaper).toHaveBeenCalledWith(SESSION, 'paper_001'));
  expect(base.deletePaper).not.toHaveBeenCalled();
  expect(onRefresh).toHaveBeenCalled();

  fireEvent.click(screen.getByRole('button', { name: 'Delete All Pruned Papers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Yes' }));
  await waitFor(() => expect(base.deleteAllPrunedPapers).toHaveBeenCalledWith(SESSION));
});

test('critiques of an earlier session paper use its history critique routes', async () => {
  const base = makeBase();
  renderSession(base);
  await expand(base);

  fireEvent.click(screen.getByRole('button', { name: /Critique/ }));
  await hoisted.critiqueProps.onGetCritiques();
  await hoisted.critiqueProps.onGenerateCritique('prompt', { model: 'm' });
  expect(base.getHistoryPaperCritiques).toHaveBeenCalledWith(SESSION, 'paper_001');
  expect(base.generateHistoryPaperCritique).toHaveBeenCalledWith(SESSION, 'paper_001', 'prompt', { model: 'm' });
  expect(base.getPaperCritiques).not.toHaveBeenCalled();
  expect(base.generatePaperCritique).not.toHaveBeenCalled();
});

test('live refresh reacts to the earlier session source, not the active paper with the same id', async () => {
  const base = makeBase();
  renderSession(base);
  await expand(base);
  base.getHistoryPaper.mockClear();
  base.getHistoryPaper.mockResolvedValue({ content: 'Earlier body with proof', outline: '', title: 'Earlier Paper' });

  await act(async () => {
    await hoisted.handlers.novel_proof_discovered({ source_type: 'paper', source_id: 'paper_001' });
  });
  expect(base.getHistoryPaper).not.toHaveBeenCalled();

  await act(async () => {
    await hoisted.handlers.novel_proof_discovered({ source_type: 'paper', source_id: `${SESSION}:paper_001` });
  });
  expect(base.getHistoryPaper).toHaveBeenCalledWith(SESSION, 'paper_001');
  expect(await screen.findByText('Earlier body with proof')).toBeInTheDocument();
});

test('downloads of an earlier session paper name the session', async () => {
  const base = makeBase();
  renderSession(base);
  await expand(base);

  fireEvent.click(screen.getByRole('button', { name: 'Download PDF' }));
  await waitFor(() => expect(downloadPDFViaBackend).toHaveBeenCalledTimes(1));
  expect(downloadPDFViaBackend.mock.calls[0][2]).toContain(SESSION.slice(0, 16));
  expect(downloadPDFViaBackend.mock.calls[0][2]).toContain('paper_001');
});

test('without a session id the active session behaves as before', async () => {
  const base = makeBase();
  render(
    <PaperLibrary
      papers={[{ ...PAPER, session_id: undefined }]}
      onRefresh={vi.fn()}
      api={base}
      capabilities={{}}
    />,
  );
  await waitFor(() => expect(base.getCurrentSession).toHaveBeenCalled());
  fireEvent.click(screen.getByText('Earlier Paper'));
  await waitFor(() => expect(base.getAutonomousPaper).toHaveBeenCalledWith('paper_001'));
  expect(base.getHistoryPaper).not.toHaveBeenCalled();
  expect(hoisted.getSourceState).toHaveBeenCalledWith('paper', 'paper_001', 'autonomous');
  expect(await screen.findByTestId('viewer')).toHaveAttribute('data-document', 'paper:active_session:paper_001');
});
